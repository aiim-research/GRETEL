"""Score a Claude judge's cell offline, from the answers in the cache, and compare it with an open judge on
the same instances (docs/narratives/PLAN_CROSS_JUDGE.md).

    python scripts/narr_claude_score.py --run-root RUN --judge claude-fable-5-2-judge \
        --narrator qwen3.5-27b --against gpt-oss-20b --output rows.json

It replays the probe with the backend in offline mode, so it makes no call: an instance whose answers are
not in the cache comes out as `model_error` and is dropped, which is what lets a partial fill be scored.
The replay is the matrix's own (same oracle, same preprocessing, same scoring), so these numbers are
comparable cell by cell with the rest of the paper.

Prints, per arm: success with and without the explanation, the difference, the discordant pairs and a
two-sided sign test, the same for the open judge on the instances that both judged, and how often the
explanation rescues an instance where the control fails. `--output` writes one row per instance.
"""
import argparse
import copy
import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sign_test(diffs):
    wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.0
    return wins, losses, p


def outcome(record, side):
    value = record.get(side)
    return value if isinstance(value, dict) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', required=True)
    parser.add_argument('--judge', required=True)
    parser.add_argument('--narrator', required=True)
    parser.add_argument('--against', help='an open judge of the same run, for the same instances')
    parser.add_argument('--output')
    parser.add_argument('--work', help='where the replayed records go (default: a sibling of the run)')
    parser.add_argument('--online', action='store_true',
                        help='call the model for what the cache is missing, instead of dropping it. '
                             'Needs --max-calls: the run is refused if it would ask for more than that, '
                             'so a new condition cannot spend the subscription by surprise.')
    parser.add_argument('--max-calls', type=int, help='the most calls --online may make')
    args = parser.parse_args()
    if args.online and not args.max_calls:
        parser.error('--online needs --max-calls')

    from scripts import paper_probe_matrix as matrix
    from scripts.run_paper_probes import execute, load_dumps
    from src.core.factory_base import get_instance_kvargs

    run = Path(args.run_root).resolve()
    manifest = json.loads((run / 'matrix.json').read_text())
    entry = next((e for e in manifest['configuration']['judges'] if e['id'] == args.judge), None)
    if entry is None:
        raise SystemExit(f'{args.judge} is not in {run.name}: extend the run with the configuration that has it')
    context, config = matrix.run_config(run / 'configs' / f'judge-{args.judge}.json')
    role = copy.deepcopy(config['judge'])
    if not role['class'].endswith('ClaudeCLILLM'):
        raise SystemExit(f'{args.judge} is not a ClaudeCLILLM judge')
    role['parameters']['offline'] = not args.online   # offline drops what is missing instead of calling
    judge = get_instance_kvargs(role['class'], {'context': context, 'local_config': role})
    keep = matrix.source_filter(manifest, entry.get('source_filter'))
    dumps = [dump for dump in load_dumps(run / 'generated' / args.narrator) if keep(dump[1])]
    if not dumps:
        raise SystemExit(f'{args.narrator} has no generated output in {run.name} that this judge evaluates')
    if args.online:
        # Recourse asks one call per arm of every first-pass record it can replay, so the ceiling is
        # known before anything is sent. Refusing above --max-calls keeps a mistyped run from spending.
        eligible = sum(record.get('input_status', record.get('status')) == 'success'
                       and (not config['probes']['recourse'].get('arms')
                            or record.get('arm') in config['probes']['recourse']['arms'])
                       for _, payload, _ in dumps
                       for record in payload['data']['counterfactuals'])
        arms = 2 if config['probes']['recourse'].get('control', True) else 1
        upper = eligible * arms * len(config['probes']['recourse']['conditions'])
        print(f'online: at most {upper} calls ({eligible} records x {arms} arms '
              f"x {len(config['probes']['recourse']['conditions'])} conditions), cap {args.max_calls}", flush=True)
        if upper > args.max_calls:
            raise SystemExit(f'refused: {upper} calls is over the cap of {args.max_calls}')
    work = Path(args.work) if args.work else run.parent / (run.name + '-claude-score') / args.judge / args.narrator
    output, _ = execute(judge, dumps, config, context, ['recourse'], work)

    open_records = {}
    if args.against:
        for path in glob.glob(str(run / 'probes' / args.narrator / args.against / '*/recourse/*/*.json')):
            document = json.loads(Path(path).read_text())
            for index, record in enumerate(document['counterfactuals']):
                open_records[(str(document['id']), document['fold_id'], index)] = record

    rows = []
    for path in sorted(glob.glob(str(output / 'recourse/*/*.json'))):
        document = json.loads(Path(path).read_text())
        for index, record in enumerate(document['counterfactuals']):
            with_, without = outcome(record, 'with_explanation'), outcome(record, 'without_explanation')
            if with_ is None or without is None or 'model_error' in (with_['status'], without['status']):
                continue                           # not in the cache: this instance was not filled
            other = open_records.get((str(document['id']), document['fold_id'], index)) or {}
            other_with, other_without = outcome(other, 'with_explanation'), outcome(other, 'without_explanation')
            rows.append({'id': str(document['id']), 'fold_id': document['fold_id'], 'arm': record.get('arm'),
                         'with': bool(with_.get('successful')), 'without': bool(without.get('successful')),
                         'reused_original': with_['status'] == 'reused_original',
                         'unparsed': with_['status'] == 'judge_unparsed',
                         'open_with': bool(other_with.get('successful')) if other_with else None,
                         'open_without': bool(other_without.get('successful')) if other_without else None})
    if args.output:
        Path(args.output).write_text(json.dumps(rows, indent=1) + '\n')
    if not rows:
        print('No instance of this cell is in the cache: fill it first with scripts/narr_claude_fill.py')
        return 1
    for arm in sorted({row['arm'] for row in rows}):
        sub = [row for row in rows if row['arm'] == arm]
        n = len(sub)
        with_rate = sum(row['with'] for row in sub) / n
        without_rate = sum(row['without'] for row in sub) / n
        wins, losses, p = sign_test([int(row['with']) - int(row['without']) for row in sub])
        print(f'{args.judge} {args.narrator} {arm}: n={n} with={with_rate:.2f} without={without_rate:.2f} '
              f'diff={with_rate - without_rate:+.2f} only-with={wins} only-without={losses} p={p:.4f}')
        print(f'  reused_original={sum(row["reused_original"] for row in sub)} '
              f'unparsed={sum(row["unparsed"] for row in sub)}')
        fails = [row for row in sub if not row['without']]
        if fails:
            rescued = sum(row['with'] for row in fails)
            print(f'  the control fails in {len(fails)}/{n}; the explanation rescues {rescued} '
                  f'({rescued / len(fails):.0%})')
        both = [row for row in sub if row['open_with'] is not None]
        if both:
            ow = sum(row['open_with'] for row in both) / len(both)
            oo = sum(row['open_without'] for row in both) / len(both)
            w2, l2, p2 = sign_test([int(row['open_with']) - int(row['open_without']) for row in both])
            print(f'  {args.against} on the same {len(both)}: with={ow:.2f} without={oo:.2f} '
                  f'diff={ow - oo:+.2f} {w2}:{l2} p={p2:.4f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
