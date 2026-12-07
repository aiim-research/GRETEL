"""Write the case files that blind subagents answer (see docs/narratives/PLAN_RECOURSE_ORACLE.md).

    python tools/subagent_probe/write_cases.py ITEMS.json --kind narrator|judge --dir CASES --prefix n --out BATCHES.json [--size 5]

ITEMS.json is the output of scripts/narr_subagent_probe.py narrators (keys "<run>:<id>") or judges
(keys "<run>:<id>:<arm>", with a prompt hash). Several judge item files can be given (one per narrator):
the control prompts, identical across narrators, are kept once. A batch never mixes runs (oracles) or
arms, and a judge batch with explanations holds one narrator, so no agent sees the same pair twice.
Cases are labelled c1..cN and the file names carry no run, arm or narrator.
"""
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('items', nargs='+', help='item files; for judges, NARRATOR=FILE')
    parser.add_argument('--kind', choices=('narrator', 'judge'), required=True)
    parser.add_argument('--dir', required=True)
    parser.add_argument('--prefix', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--size', type=int, default=5)
    args = parser.parse_args()
    groups, seen = {}, set()
    for spec in args.items:
        narrator, path = spec.split('=', 1) if '=' in spec else ('', spec)
        for item in json.load(open(path)):
            if args.kind == 'narrator':
                group, answer_key = (item['key'].split(':')[0],), item['key']
            else:
                if item['hash'] in seen:
                    continue
                seen.add(item['hash'])
                group = (item['arm'], item['run']) if item['arm'] == 'without' else (item['arm'], narrator, item['run'])
                answer_key = item['hash']
            groups.setdefault(group, []).append((answer_key, item))
    batches = []
    for group in sorted(groups):
        members = groups[group]
        for start in range(0, len(members), args.size):
            chunk = members[start:start + args.size]
            path = f'{args.dir}/{args.prefix}{len(batches) + 1:02d}.md'
            with open(path, 'w') as handle:
                for k, (_, item) in enumerate(chunk, 1):
                    handle.write(f'===== CASE c{k} =====\n\n----- SYSTEM -----\n{item["system"]}\n\n'
                                 f'----- USER -----\n{item["prompt"]}\n\n')
            batches.append({'file': path, 'n': len(chunk), 'group': list(group),
                            'cases': {f'c{k}': key for k, (key, _) in enumerate(chunk, 1)}})
    json.dump(batches, open(args.out, 'w'), indent=1)
    print(len(batches), 'batches;', {' '.join(g): len(m) for g, m in groups.items()})
    print('Workflow args:', json.dumps([{'file': b['file'], 'n': b['n']} for b in batches]))


if __name__ == '__main__':
    main()
