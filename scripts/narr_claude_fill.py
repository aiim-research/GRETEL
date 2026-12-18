"""Answer in parallel, ahead of the matrix, the prompts that a Claude model of a run will receive, so the
matrix then replays it from the cache of src/LLMexplaneability/claude_cli.py without waiting call by call
(docs/narratives/PLAN_CROSS_JUDGE.md).

    # a narrator: every generation prompt of the run's frozen pairs, as regenerate_saved sends them
    python scripts/narr_claude_fill.py --run-root RUN --generator claude-opus-5-5 [--limit N] [--dry-run]
    # a judge: the prompts that another judge already received in the same cells (the prompts do not depend
    # on the judge), for the narrators, conditions and arms of this judge's configuration
    python scripts/narr_claude_fill.py --run-root RUN --judge claude-fable-5-2-judge-blind --from gpt-oss-20b-blind

The model, its effort and the cache come from the run's own configuration of that id (configs/), so the
answers land where the matrix will look for them. --dry-run counts the prompts, those already cached and an
estimate of the input tokens (characters / 4) and calls nothing. --limit keeps the first N prompts (in the
order of narrators, sources and records), for a pilot. At the end it prints the tokens and the list-price
cost that the CLI reported for the answers in the cache.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.LLMexplaneability.claude_cli import BillingStop, ask, read_cached  # noqa: E402


def entry_parameters(run, role, tag):
    path = run / 'configs' / f'{role}-{tag}.json'
    if not path.exists():
        raise SystemExit(f'{path} is missing: extend the run with the configuration that has {tag}')
    config = json.loads(path.read_text())
    if not config[role]['class'].endswith('ClaudeCLILLM'):
        raise SystemExit(f'{tag} is not a ClaudeCLILLM model')
    p = config[role]['parameters']
    return {'model': p['model'], 'effort': p.get('effort', 'high'),
            'cache_dir': p.get('cache_dir', '~/projects/gretel-data/narratives/claude-cache')}


def generation_prompts(run, arms=None, directions=None):
    """(system, prompt, seed) of the generation calls of the run, in the order of regenerate_saved, with the
    seed it would pass (None for the base sample).

    ``arms`` and ``directions`` keep part of them. Recourse reads only the `direct` narrative of its arm
    (`src/utils/probe_inputs.py`), so --arm minimized --direction direct fills a Recourse-only cell with
    about a ninth of the calls. The directions left out come back as `model_error`, which marks the other
    probes' records of that run and nothing else: the arm's `input_status` stays `success`, which is what
    Recourse reads. Use the whole fill for a run whose Reconstruction or Consistency cells matter."""
    from scripts.paper_probe_matrix import frozen_dumps
    items = []
    for path, payload, _ in frozen_dumps(run):
        for record in payload['data']['counterfactuals']:
            if record.get('input_status', record.get('status')) != 'success':
                continue
            if arms and record.get('arm') not in arms:
                continue
            for direction in record.get('directions', ('direct', 'inverse')):
                if directions and direction not in directions:
                    continue
                request = record[direction + '_generation']['judge_request']
                items.append((request['system'], request['prompt'], request.get('seed_offset', 0) or None))
    return items


def judge_prompts(run, tag, source, narrators=None):
    """(system, prompt, None) of every call of judge `tag`, taken from the records of judge `source` in the
    cells that `tag` evaluates, restricted to the conditions and arms of `tag`'s Recourse configuration."""
    from scripts.paper_probe_matrix import judges_cell
    from scripts.run_paper_probes import condition_tag
    config = json.loads((run / 'matrix.json').read_text())['configuration']
    entry = next(e for e in config['judges'] if e['id'] == tag)
    probes = entry.get('probes', config['probes'])
    if set(probes) != {'recourse'}:
        raise SystemExit(f'{tag}: only a Recourse-only judge can take its prompts from another judge')
    options = probes['recourse']
    tags = [condition_tag(c) for c in options['conditions']]
    arms = set(options.get('arms') or [])
    items = []
    for generator in config['generators']:
        g = generator['id']
        if narrators and g not in narrators:
            continue
        if not judges_cell(config, g, tag):
            continue
        for condition in tags:
            for path in sorted((run / 'probes' / g / source).glob(f'*/recourse/{condition}/*.json')):
                for record in json.loads(path.read_text())['counterfactuals']:
                    if arms and record.get('arm') not in arms:
                        continue
                    for side in ('with_explanation', 'without_explanation'):
                        request = (record.get(side) or {}).get('judge_request') if isinstance(record.get(side), dict) else None
                        if request:
                            items.append((request['system'], request['prompt'], None))
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', action='append', required=True)
    parser.add_argument('--generator')
    parser.add_argument('--judge')
    parser.add_argument('--from', dest='source', help='the judge whose records give the prompts')
    parser.add_argument('--narrator', action='append', help='only these narrators (a judge fill); repeatable')
    parser.add_argument('--arm', action='append', help='only these arms (a generator fill); repeatable')
    parser.add_argument('--direction', action='append',
                        help='only these generation directions (a generator fill); Recourse needs only direct')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if bool(args.generator) == bool(args.judge) or (args.judge and not args.source):
        parser.error('give --generator ID, or --judge ID with --from JUDGE')
    work, settings = [], None
    for root in args.run_root:
        run = Path(root).resolve()
        role, tag = ('generator', args.generator) if args.generator else ('judge', args.judge)
        params = entry_parameters(run, role, tag)
        if settings not in (None, params):
            raise SystemExit('The runs configure this model differently')
        settings = params
        items = (generation_prompts(run, args.arm, args.direction) if args.generator
                 else judge_prompts(run, tag, args.source, args.narrator))
        limits = args.narrator or (args.arm or []) + (args.direction or [])
        print(f'{run.name}: {len(items)} prompts' + (f" ({', '.join(limits)})" if limits else ''), flush=True)
        work.extend(items)
    seen, unique = set(), []
    for item in work:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    if args.limit:
        unique = unique[:args.limit]
    model, effort, cache = settings['model'], settings['effort'], settings['cache_dir']
    missing = [item for item in unique if read_cached(cache, model, effort, *item) is None]
    chars = sum(len(s) + len(p) for s, p, _ in missing)
    print(f'{model} (effort {effort}): {len(unique)} distinct prompts, {len(unique) - len(missing)} cached, '
          f'{len(missing)} to answer, about {chars / 4 / 1e6:.2f} M input tokens of prompt', flush=True)
    failures = 0
    if not args.dry_run and missing:
        with ThreadPoolExecutor(args.jobs) as pool:
            futures = [pool.submit(ask, model, effort, s, p, seed, cache) for s, p, seed in missing]
            for done, future in enumerate(as_completed(futures), 1):
                try:
                    future.result()
                except BillingStop as exc:
                    # Rodrigo's hard rule: nothing here may cost the company money. A refusal about credit,
                    # billing or a usage limit stops the batch; what is answered stays in the cache.
                    for pending in futures:
                        pending.cancel()
                    print('STOPPED, a call was refused for credit, billing or usage:', exc, flush=True)
                    print('Nothing was retried. Tell Rodrigo before running this again.', flush=True)
                    return 2
                except Exception as exc:
                    failures += 1
                    print('FAILED:', exc, flush=True)
                if done % 25 == 0 or done == len(futures):
                    print(f'{done}/{len(futures)} answered ({failures} failed)', flush=True)
    tokens = {'input': 0, 'output': 0, 'cache_read': 0, 'cache_creation': 0, 'cost_usd': 0.0, 'answers': 0}
    for item in unique:
        record = read_cached(cache, model, effort, *item)
        if record is None:
            continue
        tokens['answers'] += 1
        for usage in (record.get('model_usage') or {}).values():
            tokens['input'] += usage.get('inputTokens', 0)
            tokens['output'] += usage.get('outputTokens', 0)
            tokens['cache_read'] += usage.get('cacheReadInputTokens', 0)
            tokens['cache_creation'] += usage.get('cacheCreationInputTokens', 0)
            tokens['cost_usd'] += usage.get('costUSD', 0.0)
    print('cache of these prompts:', json.dumps(tokens), flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
