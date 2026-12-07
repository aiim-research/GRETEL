"""How reachable the target class is for Recourse, without any judge.

For each minimized counterfactual of a narrator's probe inputs, draws edit sets
that obey the Recourse rules (no original edit reused, only the shown nodes,
at most B elementary edits counted as the probe counts them) and asks the
replayed oracle whether they reach the target class:

- random: edge removals, edge additions and atom substitutions (an atom takes
  the descriptor columns of another atom of a different element, keeping its
  index and coordinates) drawn uniformly;
- rule: the original edits repeated elsewhere, which is what a judge that
  follows the explanation literally would do: each removed (added) edge becomes
  another present (absent) edge between atoms of the same elements, and each
  edited atom's transitions are applied to another atom with the same element.

Budgets B: the record budget K, 1.5 K, 2 K and the seed's size. Writes one row
per (instance, strategy, budget) with the number of draws, valid draws and
successes. Also checks that the original edits reach the target (replay check).

    python scripts/narr_recourse_ceiling.py --run-root RUN --narrator qwen3.5-27b \
        --config RUN/configs/judge-gpt-oss-20b.json --output rows.jsonl [--draws 40]
    python scripts/narr_recourse_ceiling.py --inputs 'RESULTS/.../probe_inputs/*/run_1/fold_0/*.json' \
        --config CONTEXT.json --output rows.jsonl

--inputs reads the first-pass dumps directly (no narrator needed); the oracle is the one each
dump names, so the same script measures any oracle the pairs were computed against.
"""
import argparse
import copy
import glob
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

KEEP = {'Idx', 'x', 'y'}  # columns an atom substitution leaves alone (index and drawing coordinates)


def element_of(row, columns):
    """A hashable element label of a node: its atomic number (BBBP) or one-hot element column (AIDS)."""
    if 'AtomicNum' in columns:
        return ('Z', row[columns['AtomicNum']])
    hot = [name for name, c in columns.items() if name not in ('chem', 'charge', 'x', 'y') and row[c] == 1.0]
    return ('E', tuple(hot))


def count(delta):
    return sum(len(delta[k]) for k in ('edges_added', 'edges_removed', 'features_changed'))


def substitution(instance, node, donor_row, columns):
    changes = []
    for name, c in columns.items():
        if name in KEEP:
            continue
        old, new = float(instance.node_features[node, c]), float(donor_row[c])
        if old != new:
            changes.append({'node': node, 'feature': name, 'from': old, 'to': new})
    return changes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run-root')
    parser.add_argument('--inputs', help='glob of first-pass probe-input dumps, instead of --run-root')
    parser.add_argument('--narrator', default='qwen3.5-27b')
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--draws', type=int, default=40)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)

    from src.utils.context import Context
    from src.dataset.dataset_factory import DatasetFactory
    from src.oracle.oracle_factory import OracleFactory
    from src.utils.probe_graph import restore, apply_edits
    from src.utils.probe_common import validate_delta

    context = Context.get_context(args.config)
    if (args.inputs is None) == (args.run_root is None):
        parser.error('give exactly one of --run-root and --inputs')
    pattern = args.inputs or os.path.join(args.run_root, 'generated', args.narrator, 'probe_inputs', '*.json')
    paths = sorted(glob.glob(pattern))
    if args.limit:
        paths = paths[:args.limit]
    rng = random.Random(args.seed)
    oracles, rows = {}, []
    pool = []  # descriptor rows of every factual atom, for substitutions
    loaded = [json.load(open(p))['data'] for p in paths]
    for data in loaded:
        for cf in data['counterfactuals']:
            if cf['arm'] == 'minimized':
                pool.extend(cf['input']['node_features'][:cf.get('shown_nodes') or len(cf['input']['node_features'])])
    for path, data in zip(paths, loaded):
        key = json.dumps({'dataset': data['dataset'], 'oracle': data['oracle']}, sort_keys=True)
        if key not in oracles:
            dataset = DatasetFactory(context).get_dataset(copy.deepcopy(data['dataset']))
            oracles[key] = (dataset, OracleFactory(context).get_oracle(copy.deepcopy(data['oracle']), dataset))
        dataset, oracle = oracles[key]
        columns = data['feature_map']
        seed_size = {cf['arm']: cf for cf in data['counterfactuals']}.get('seed', {}).get('truth', {}).get('size')
        for cf in data['counterfactuals']:
            if cf['arm'] != 'minimized':
                continue
            instance = restore(cf['input'], dataset)
            truth = validate_delta({k: v for k, v in cf['truth'].items() if k != 'size'}, instance.directed,
                                   feature_match='transition')
            target = cf['target_label']
            n = cf.get('shown_nodes') or len(instance.data)
            k = cf['recourse_budget']
            seed_k = sum(seed_size[t] for t in ('edges_added', 'edges_removed', 'features_changed')) if seed_size else None

            def outcome(delta):
                try:
                    candidate = apply_edits(instance, delta, columns)
                    dataset.manipulate(candidate)
                    return int(oracle.predict(candidate)) == target
                except (ValueError, IndexError, TypeError, NotImplementedError):
                    return None

            replay = outcome(truth)
            truth_edges = {tuple(e) for e in truth['edges_added'] + truth['edges_removed']}
            edited = {c['node'] for c in truth['features_changed']}
            present = [(u, v) for u in range(n) for v in range(u + 1, n) if instance.data[u, v] and (u, v) not in truth_edges]
            absent = [(u, v) for u in range(n) for v in range(u + 1, n) if not instance.data[u, v] and (u, v) not in truth_edges]
            free = [u for u in range(n) if u not in edited]
            elem = {u: element_of(instance.node_features[u], columns) for u in range(n)}

            def random_delta(budget):
                delta = {'edges_added': [], 'edges_removed': [], 'features_changed': []}
                used_edges, used_nodes = set(), set()
                for _ in range(budget * 4):
                    if count(delta) >= budget:
                        break
                    kind = rng.choice(('remove', 'add', 'atom'))
                    if kind == 'remove' and present:
                        e = rng.choice(present)
                        if e not in used_edges:
                            used_edges.add(e); delta['edges_removed'].append(list(e))
                    elif kind == 'add' and absent:
                        e = rng.choice(absent)
                        if e not in used_edges:
                            used_edges.add(e); delta['edges_added'].append(list(e))
                    elif kind == 'atom' and free:
                        u = rng.choice(free)
                        donor = rng.choice(pool)
                        if u in used_nodes or element_of(donor, columns) == elem[u]:
                            continue
                        changes = substitution(instance, u, donor, columns)
                        if changes and count(delta) + len(changes) <= budget:
                            used_nodes.add(u); delta['features_changed'].extend(changes)
                return delta if count(delta) else None

            def rule_delta(budget):
                delta = {'edges_added': [], 'edges_removed': [], 'features_changed': []}
                used_edges, used_nodes = set(), set()
                for field, options in (('edges_removed', present), ('edges_added', absent)):
                    for u, v in truth[field]:
                        same = [e for e in options if e not in used_edges and
                                {elem[e[0]], elem[e[1]]} == {elem.get(u), elem.get(v)}]
                        if same and count(delta) < budget:
                            e = rng.choice(same); used_edges.add(e); delta[field].append(list(e))
                by_node = {}
                for c in truth['features_changed']:
                    by_node.setdefault(c['node'], []).append(c)
                for node, changes in by_node.items():
                    same = [u for u in free if u not in used_nodes and elem[u] == elem.get(node)]
                    if not same:
                        continue
                    u = rng.choice(same)
                    moved = [{'node': u, 'feature': c['feature'], 'from': float(instance.node_features[u, columns[c['feature']]]),
                              'to': c['to']} for c in changes if c['feature'] in columns and c['feature'] not in KEEP]
                    moved = [c for c in moved if c['from'] != c['to']]
                    if moved and count(delta) + len(moved) <= budget:
                        used_nodes.add(u); delta['features_changed'].extend(moved)
                return delta if count(delta) else None

            budgets = sorted({k, math.ceil(1.5 * k), 2 * k} | ({seed_k} if seed_k else set()))
            for budget in budgets:
                for strategy, draw in (('random', random_delta), ('rule', rule_delta)):
                    results = [outcome(d) for d in (draw(budget) for _ in range(args.draws)) if d is not None]
                    rows.append({'source': os.path.basename(path), 'id': cf['input']['id'], 'k': k, 'seed_k': seed_k,
                                 'budget': budget, 'factor': 'seed' if budget == seed_k else round(budget / k, 2),
                                 'strategy': strategy, 'replay': replay, 'input_label': cf['input_label'],
                                 'target': target, 'draws': len(results),
                                 'valid': sum(r is not None for r in results), 'success': sum(bool(r) for r in results)})
        print(os.path.basename(path), 'done', flush=True)
    with open(args.output, 'w') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')
    print(len(rows), 'rows written to', args.output)


if __name__ == '__main__':
    main()
