"""Recourse with externally answered prompts: build the narrator and judge prompts of a sample
of first-pass pairs, and score answers obtained elsewhere (e.g. from subagents) with the
probe's own code.

Internal control for the narrative paper (task B3 of the PhD repo): it asks whether a capable
judge uses the room the descriptor oracle leaves, against the GCN oracle, on the same
molecules. Nothing here calls a model: the prompts are the ones the matrix would send
(the narrator prompt saved by the first pass, the Recourse prompt built by
src/utils/recourse_probe.py), and the answers are replayed through
src/utils/probe_inputs.run_saved, so parsing, budget, reuse of original edits, preprocessing
and the oracle call are exactly the probe's.

    select     --run NAME=GLOB ... --n 30 --seed 0 --out sel.json
    narrators  --sel sel.json --out narrator_items.json
    judges     --sel sel.json --narratives narratives.json --config CONTEXT --out judge_items.json [--blind-domain]
    score      --sel sel.json --narratives narratives.json --items judge_items.json --answers answers.json \
               --config CONTEXT --out records.json [--blind-domain]

narratives.json and answers.json map an item key to the raw text answered for it.
"""
import argparse
import copy
import glob
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_run(pattern):
    """id -> (path, saved data, index of the minimized record) for one first-pass run."""
    out = {}
    for path in sorted(glob.glob(pattern)):
        data = json.load(open(path))['data']
        for index, record in enumerate(data['counterfactuals']):
            if record.get('arm') == 'minimized':
                out[str(record['input']['id'])] = (path, data, index)
    return out


def eligible(record):
    size = (record.get('truth') or {}).get('size') or {}
    return (record.get('input_status', record.get('status')) == 'success'
            and not size.get('nodes_removed') and not size.get('nodes_added'))


def cmd_select(args):
    runs = dict(item.split('=', 1) for item in args.run)
    loaded = {name: load_run(pattern) for name, pattern in runs.items()}
    common = set.intersection(*[{i for i, (_, d, k) in run.items() if eligible(d['counterfactuals'][k])}
                                for run in loaded.values()])
    ids = sorted(random.Random(args.seed).sample(sorted(common, key=int), args.n), key=int)
    json.dump({'runs': runs, 'ids': ids, 'eligible': len(common), 'seed': args.seed}, open(args.out, 'w'), indent=1)
    print(len(common), 'eligible in every run;', len(ids), 'selected:', ids)


def selected(sel):
    for name, pattern in sel['runs'].items():
        run = load_run(pattern)
        for i in sel['ids']:
            yield name, i, run[i]


def cmd_narrators(args):
    sel = json.load(open(args.sel))
    items = []
    for name, i, (_, data, index) in selected(sel):
        request = data['counterfactuals'][index]['direct_generation']['judge_request']
        items.append({'key': f'{name}:{i}', 'system': request['system'], 'prompt': request['prompt']})
    json.dump(items, open(args.out, 'w'), indent=1)
    print(len(items), 'narrator items')


class Replay:
    """A judge for run_saved: records the prompts it is sent and answers from a table (or '{}')."""

    def __init__(self, answers=None):
        self.local_config = {'parameters': {'model': 'external-subagent'}}
        self.prompts, self.answers = [], answers or {}

    def explain_many(self, prompts):
        self.prompts.extend(prompts)
        return [self.answers.get(prompt_key(system, prompt), '{}') for system, prompt in prompts]


def prompt_key(system, prompt):
    import hashlib
    return hashlib.sha256((system + '\x00' + prompt).encode()).hexdigest()


def narrated(data, index, text, blind=False):
    """The saved data with only the minimized record, narrated with text in the direct direction.
    blind removes the mechanism from the domain text the judge sees (the narrator already had it)."""
    from src.utils.probe_common import blind_domain, generation_outcome
    saved = copy.deepcopy(data)
    if blind:
        saved['domain'] = blind_domain(saved['domain'])
    record = saved['counterfactuals'][index]
    request = record['direct_generation']['judge_request']
    record['directions'] = ['direct']
    record['direct_output'] = text
    record['direct_generation'] = generation_outcome({'status': 'success', 'judge_output': text, 'judge_request': request},
                                                     record['input']['directed'])
    saved['counterfactuals'] = [record]
    saved['generator'] = {'class': 'external', 'parameters': {'model': 'external-narrator'}}
    return saved


def oracle_for(context, data, cache):
    from src.dataset.dataset_factory import DatasetFactory
    from src.oracle.oracle_factory import OracleFactory
    key = json.dumps({'dataset': data['dataset'], 'oracle': data['oracle']}, sort_keys=True)
    if key not in cache:
        dataset = DatasetFactory(context).get_dataset(copy.deepcopy(data['dataset']))
        cache[key] = (dataset, OracleFactory(context).get_oracle(copy.deepcopy(data['oracle']), dataset))
    return cache[key]


def replay(sel, narratives, context, answers=None, blind=False):
    """Run Recourse at the record budget on every selected pair; returns [(run, id, record, prompts)]."""
    from src.utils.probe_inputs import run_saved
    cache, out = {}, []
    for name, i, (_, data, index) in selected(sel):
        dataset, oracle = oracle_for(context, data, cache)
        judge = Replay(answers)
        saved = narrated(data, index, narratives.get(f'{name}:{i}', ''), blind)
        records = run_saved('recourse', judge, saved, 'off', 'dict', 'transition', True, oracle.predict, dataset,
                            'target', None, dataset.manipulate, None, 'record', ['minimized'])
        out.append((name, i, records[0], judge.prompts))
    return out


def cmd_judges(args):
    from src.utils.context import Context
    sel, narratives = json.load(open(args.sel)), json.load(open(args.narratives))
    items, skipped = [], []
    for name, i, record, prompts in replay(sel, narratives, Context.get_context(args.config), blind=args.blind_domain):
        if not prompts:
            skipped.append((name, i, record.get('status'), record.get('error')))
            continue
        for arm, (system, prompt) in zip(('with', 'without'), prompts):
            items.append({'key': f'{name}:{i}:{arm}', 'run': name, 'id': i, 'arm': arm, 'hash': prompt_key(system, prompt),
                          'system': system, 'prompt': prompt})
    json.dump(items, open(args.out, 'w'), indent=1)
    print(len(items), 'judge items;', len(skipped), 'pairs without a judge call:', skipped)


def sign_test(diffs):
    wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.0
    return wins, losses, p


def cmd_score(args):
    from src.utils.context import Context
    sel, narratives = json.load(open(args.sel)), json.load(open(args.narratives))
    listed = json.load(open(args.items))
    items = {item['key']: item for item in listed}
    raw = json.load(open(args.answers))
    # Keys are item keys or prompt hashes (a hash answers the same prompt for every narrator, e.g. the control).
    hashes = {item['hash'] for item in listed}
    answers = {(items[key]['hash'] if key in items else key): text for key, text in raw.items()
               if key in items or key in hashes}
    rows = []
    for name, i, record, prompts in replay(sel, narratives, Context.get_context(args.config), answers, args.blind_domain):
        row = {'run': name, 'id': i, 'status': record.get('status'), 'error': record.get('error')}
        for arm in ('with_explanation', 'without_explanation'):
            side = record.get(arm) or {}
            row[arm] = bool(side.get('successful'))
            row[arm + '_status'] = side.get('status')
            row[arm + '_error'] = side.get('error')
            row[arm + '_edits'] = side.get('edits')
        rows.append(row)
    json.dump(rows, open(args.out, 'w'), indent=1)
    for name in sel['runs']:
        rs = [r for r in rows if r['run'] == name]
        w = sum(r['with_explanation'] for r in rs)
        wo = sum(r['without_explanation'] for r in rs)
        wins, losses, p = sign_test([int(r['with_explanation']) - int(r['without_explanation']) for r in rs])
        print(f'{name}: n {len(rs)}, with {w} ({w / len(rs):.2f}), without {wo} ({wo / len(rs):.2f}), '
              f'only with {wins}, only without {losses}, sign test p {p:.3g}')
        for arm in ('with_explanation', 'without_explanation'):
            counts = {}
            for r in rs:
                counts[r[arm + '_status']] = counts.get(r[arm + '_status'], 0) + 1
            print('   ', arm, counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('select')
    p.add_argument('--run', action='append', required=True, help='NAME=GLOB of first-pass dumps')
    p.add_argument('--n', type=int, default=30)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    p = sub.add_parser('narrators')
    p.add_argument('--sel', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('judges')
    for flag in ('--sel', '--narratives', '--config', '--out'):
        p.add_argument(flag, required=True)
    p.add_argument('--blind-domain', action='store_true', help='judge without the mechanism in the domain text')
    p = sub.add_parser('score')
    for flag in ('--sel', '--narratives', '--items', '--answers', '--config', '--out'):
        p.add_argument(flag, required=True)
    p.add_argument('--blind-domain', action='store_true', help='as given to judges')
    args = parser.parse_args(argv)
    {'select': cmd_select, 'narrators': cmd_narrators, 'judges': cmd_judges, 'score': cmd_score}[args.command](args)


if __name__ == '__main__':
    main()
