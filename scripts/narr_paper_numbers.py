"""Every number of the narrative paper's result tables, from the saved records of the runs (no model called).

One row per run, narrator, judge, probe, condition and arm, with the definitions the tables use (checked on
14 December against the tables of the 6 December batch, cell by cell):

- generation: the narrator's direct answers whose status is success (a valid edit echo and a narrative), over
  all of them; it is the format compliance of the paper (judge "-", probe "generation").
- reconstruction: mean edge F1, precision and recall over the answers the judge returned and the strict parser
  read (status success); and, on every record whose answer exists (success or judge_unparsed), the atom-level
  F1 of narr_rescore (edges and atom events, an answer it cannot read counts 0) and, with --soft-names, the
  soft one (src/utils/soft_match.py).
- consistency: compatible verdicts over the verdicts the judge returned (status success).
- recourse: success with and without the narrative over every instance of the arm (a narrative that cannot
  be parsed fails in both arms), their difference, the discordant pairs (only with : only without) and the
  exact two-sided McNemar p; and the same two rates split by direction (1 to 0, 0 to 1) over the valid
  narratives (every record but those whose narrative could not be parsed; a failed proposal stays in).

    python scripts/narr_paper_numbers.py --run-root RUN [...] --output numbers.jsonl [--soft-names TABLE]
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.narr_rescore import load_inputs, rescore  # noqa: E402
from src.utils import soft_match  # noqa: E402


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def mcnemar(only_with, only_without):
    """Exact two-sided McNemar p: binomial test of the discordant pairs at one half."""
    n = only_with + only_without
    if not n:
        return None
    tail = sum(comb(n, k) for k in range(min(only_with, only_without) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def labels(run, narrator):
    """(source, arm) -> (input label, target label) from the narrator's probe inputs."""
    table = {}
    for path in glob.glob(os.path.join(run, 'generated', narrator, 'probe_inputs', '*.json')):
        for cf in json.load(open(path))['data']['counterfactuals']:
            table[(os.path.basename(path), cf['arm'])] = (cf.get('input_label'), cf.get('target_label'))
    return table


def generation_rows(run, name, narrator):
    counts = defaultdict(lambda: [0, 0])
    for path in glob.glob(os.path.join(run, 'generated', narrator, 'probe_inputs', '*.json')):
        for cf in json.load(open(path))['data']['counterfactuals']:
            counts[cf['arm']][1] += 1
            counts[cf['arm']][0] += (cf.get('direct_generation') or {}).get('status') == 'success'
    return [{'run': name, 'narrator': narrator, 'judge': '-', 'probe': 'generation', 'condition': '-', 'arm': arm,
             'n': total, 'valid': ok, 'rate': ok / total} for arm, (ok, total) in sorted(counts.items())]


def records(run, narrator, judge, probe):
    """(condition, source, counterfactual record) of one cell and probe."""
    for path in glob.glob(os.path.join(run, 'probes', narrator, judge, '*', probe, '*', '*.json')):
        record = json.load(open(path))
        for cf in record['counterfactuals']:
            yield Path(path).parts[-2], os.path.basename(record['source']), cf


def cell_rows(run, name, narrator, judge, resolver):
    rows = []
    inputs = load_inputs(run, narrator)
    groups = defaultdict(list)
    for condition, source, cf in records(run, narrator, judge, 'reconstruction'):
        groups[(condition, cf.get('arm'))].append((source, cf))
    for (condition, arm), items in sorted(groups.items()):
        judged = [cf for _, cf in items if cf['status'] == 'success' and cf.get('scores')]
        row = {'run': name, 'narrator': narrator, 'judge': judge, 'probe': 'reconstruction', 'condition': condition,
               'arm': arm, 'n': len(items), 'n_judged': len(judged),
               'edges_f1': mean([cf['scores']['edges']['f1'] for cf in judged]),
               'edges_precision': mean([cf['scores']['edges']['precision'] for cf in judged]),
               'edges_recall': mean([cf['scores']['edges']['recall'] for cf in judged]),
               'features_f1': mean([cf['scores']['features_changed']['f1'] for cf in judged])}
        atom, soft, answered = [], [], 0
        for source, cf in items:
            if cf['status'] not in ('success', 'judge_unparsed'):
                continue
            truth, feature_map, directed = inputs.get((source, arm), (None, {}, False))
            if truth is None:
                continue
            answered += 1
            scores, _ = rescore(cf.get('judge_output'), truth, feature_map, directed, resolver)
            atom.append(scores['all']['f1'] if scores else 0.0)
            if resolver is not None:
                soft.append(scores['soft_all']['f1'] if scores else 0.0)
        row.update(n_answered=answered, atom_all_f1=mean(atom), soft_all_f1=mean(soft) if resolver else None)
        rows.append(row)
    groups = defaultdict(list)
    for condition, source, cf in records(run, narrator, judge, 'consistency'):
        groups[(condition, cf.get('arm'))].append(cf)
    for (condition, arm), items in sorted(groups.items()):
        valid = [cf for cf in items if cf['status'] == 'success' and cf.get('consistent') is not None]
        rows.append({'run': name, 'narrator': narrator, 'judge': judge, 'probe': 'consistency', 'condition': condition,
                     'arm': arm, 'n': len(items), 'n_valid': len(valid),
                     'compatible': sum(bool(cf['consistent']) for cf in valid),
                     'rate': mean([float(bool(cf['consistent'])) for cf in valid])})
    groups = defaultdict(list)
    for condition, source, cf in records(run, narrator, judge, 'recourse'):
        groups[(condition, cf.get('arm'))].append((source, cf))
    label = labels(run, narrator)
    for (condition, arm), items in sorted(groups.items()):
        with_, without = [], []
        direction = defaultdict(lambda: ([], []))
        reused = 0
        for source, cf in items:
            a = bool((cf.get('with_explanation') or {}).get('successful'))
            b = bool((cf.get('without_explanation') or {}).get('successful'))
            with_.append(a)
            without.append(b)
            reused += (cf.get('with_explanation') or {}).get('status') == 'reused_original'
            if cf['status'] != 'unparsed':
                key = '{}to{}'.format(*label.get((source, arm), (None, None)))
                direction[key][0].append(a)
                direction[key][1].append(b)
        only_with = sum(a and not b for a, b in zip(with_, without))
        only_without = sum(b and not a for a, b in zip(with_, without))
        rate = lambda xs: sum(xs) / len(xs) if xs else None
        row = {'run': name, 'narrator': narrator, 'judge': judge, 'probe': 'recourse', 'condition': condition, 'arm': arm,
               'n': len(items), 'with': rate(with_), 'without': rate(without),
               'gain': (rate(with_) - rate(without)) if items else None, 'only_with': only_with,
               'only_without': only_without, 'p_mcnemar': mcnemar(only_with, only_without),
               'reused_original_with': reused}
        for key, (a, b) in sorted(direction.items()):
            row[f'with_{key}'], row[f'without_{key}'], row[f'n_{key}'] = rate(a), rate(b), len(a)
        rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run-root', action='append', required=True)
    parser.add_argument('--soft-names')
    parser.add_argument('--tau', type=float, default=0.7)
    parser.add_argument('--margin', type=float, default=0.1)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    resolver = soft_match.Resolver(soft_match.load_table(args.soft_names), args.tau, args.margin) if args.soft_names else None
    rows = []
    for run in args.run_root:
        name = os.path.basename(os.path.normpath(run))
        for narrator in sorted(os.listdir(os.path.join(run, 'generated'))):
            if not glob.glob(os.path.join(run, 'generated', narrator, 'probe_inputs', '*.json')):
                continue
            rows += generation_rows(run, name, narrator)
            for judge in sorted(os.listdir(os.path.join(run, 'probes', narrator))) if os.path.isdir(os.path.join(run, 'probes', narrator)) else []:
                rows += cell_rows(run, name, narrator, judge, resolver)
    with open(args.output, 'w') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')
    print(len(rows), 'rows written to', args.output)


if __name__ == '__main__':
    main()
