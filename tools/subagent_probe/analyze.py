"""Summary of a blind Recourse comparison scored by scripts/narr_subagent_probe.py score.

    python tools/subagent_probe/analyze.py NARRATOR=records.json [...] --contrast desc gcn

Per narrator and run (oracle): success with and without the explanation, their difference, the
discordant pairs and a two-sided sign test. Then the pooled difference per run (the molecules repeat
across narrators, so its p is optimistic) and the contrast between two runs: per molecule, the
difference of the explanation's effect, averaged over narrators, with a 95 % bootstrap interval over
molecules (4000 resamples, seed 0).
"""
import argparse
import json
import math
import random


def sign_test(diffs):
    wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.0
    return wins, losses, p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('records', nargs='+', help='NARRATOR=records.json')
    parser.add_argument('--contrast', nargs=2, metavar=('RUN_A', 'RUN_B'))
    args = parser.parse_args()
    rows = {name: json.load(open(path)) for name, path in (spec.split('=', 1) for spec in args.records)}
    runs = sorted({r['run'] for rs in rows.values() for r in rs})
    effect = {}
    print('narrator   run    n   with  without  diff   only-with:only-without  p')
    for name, rs in rows.items():
        for run in runs:
            sub = [r for r in rs if r['run'] == run]
            diffs = [int(r['with_explanation']) - int(r['without_explanation']) for r in sub]
            effect[(name, run)] = {r['id']: d for r, d in zip(sub, diffs)}
            w, l, p = sign_test(diffs)
            n = len(sub)
            print(f"{name:10s} {run:5s} {n:3d}  {sum(r['with_explanation'] for r in sub) / n:.2f}  "
                  f"{sum(r['without_explanation'] for r in sub) / n:.2f}    {sum(diffs) / n:+.2f}  {w}:{l}  {p:.3g}")
    for run in runs:
        diffs = [d for name in rows for d in effect[(name, run)].values()]
        w, l, p = sign_test(diffs)
        print(f'pooled {run}: {sum(diffs) / len(diffs):+.3f} ({w}:{l}, p {p:.3g}, molecules repeat across narrators)')
    if args.contrast:
        a, b = args.contrast
        ids = sorted(set.intersection(*[set(effect[(name, run)]) for name in rows for run in (a, b)]), key=str)
        per = {i: sum(effect[(name, a)][i] - effect[(name, b)][i] for name in rows) / len(rows) for i in ids}
        rng = random.Random(0)
        boots = sorted(sum(per[rng.choice(ids)] for _ in ids) / len(ids) for _ in range(4000))
        print(f'contrast {a} - {b} over {len(ids)} molecules: {sum(per.values()) / len(ids):+.3f}, '
              f'95% CI [{boots[100]:+.3f}, {boots[3899]:+.3f}]')


if __name__ == '__main__':
    main()
