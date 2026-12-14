"""Surface metrics of the narratives, and how well they predict the three probes (the paper's negative control).

For every narrative a narrator wrote (the narrative field of its direct answer, which is what the judges read
in MODE-dict), the length in tokens, distinct-1 and distinct-2, MTLD and Self-BLEU-4. Then each narrative is
joined with its own probe outcomes under one judge: Reconstruction F1 (CTX-OFF, MODE-dict; the strict edge F1
and the atom-level F1 of narr_rescore), Consistency (the three tests, consistent or not) and Recourse (success
with the narrative, all attempts in the denominator). The summary gives, per run and probe, the Spearman
correlation between each surface metric and the outcome, pooled over narrators and arms, and within narrators
(the mean of the per-narrator correlations): a larger narrator can be both more fluent and better on a probe,
which the pooled number would show as a correlation that fluency does not cause. No model is called.

    python scripts/narr_surface.py --run-root RUN [--run-root RUN ...] --rows rows.jsonl --summary summary.json

Definitions (tokens: lowercase words and numbers, `[a-z0-9]+`):
- distinct-n: distinct n-grams over n-grams of the narrative (Li et al., 2016).
- MTLD: mean of the forward and backward passes, factor threshold 0.72, partial factor at the end
  (McCarthy and Jarvis, 2010). None when no factor closes and the text has no repeated token.
- Self-BLEU-4: BLEU-4 of the narrative against every other narrative of the same run, narrator and arm as
  references (Zhu et al., 2018), clipped counts, brevity penalty to the closest reference length, and
  method-1 smoothing (epsilon 0.1 for an n-gram order without matches; Chen and Cherry, 2014). High means
  templated.
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.probe_common import narrative_field  # noqa: E402

TOKEN = re.compile(r'[a-z0-9]+')
METRICS = ('tokens', 'distinct_1', 'distinct_2', 'mtld', 'self_bleu')


def tokens(text):
    return TOKEN.findall(str(text).lower())


def ngrams(words, n):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def distinct(words, n):
    grams = ngrams(words, n)
    return len(set(grams)) / len(grams) if grams else None


def _mtld_pass(words, threshold):
    factors, types, count = 0.0, set(), 0
    for word in words:
        types.add(word)
        count += 1
        if len(types) / count <= threshold:
            factors += 1
            types, count = set(), 0
    if count:
        ttr = len(types) / count
        factors += (1 - ttr) / (1 - threshold)
    return len(words) / factors if factors else None


def mtld(words, threshold=0.72):
    forward, backward = _mtld_pass(words, threshold), _mtld_pass(list(reversed(words)), threshold)
    if forward is None or backward is None:
        return None
    return (forward + backward) / 2


def bleu(hypothesis, references, max_n=4, epsilon=0.1):
    """Sentence BLEU of one token list against several, clipped counts, method-1 smoothing."""
    if not hypothesis or not references:
        return None
    logs = []
    for n in range(1, max_n + 1):
        grams = Counter(ngrams(hypothesis, n))
        total = sum(grams.values())
        if not total:
            return 0.0
        ceiling = Counter()
        for reference in references:
            for gram, value in Counter(ngrams(reference, n)).items():
                if value > ceiling[gram]:
                    ceiling[gram] = value
        matches = sum(min(value, ceiling[gram]) for gram, value in grams.items())
        logs.append(math.log((matches if matches else epsilon) / total))
    length = len(hypothesis)
    closest = min((len(r) for r in references), key=lambda r: (abs(r - length), r))
    penalty = 1.0 if length > closest else math.exp(1 - closest / length)
    return penalty * math.exp(sum(logs) / max_n)


def self_bleu(group):
    """Self-BLEU of every token list of a group against the others."""
    return [bleu(words, group[:i] + group[i + 1:]) for i, words in enumerate(group)]


def narratives(run, narrator):
    """(source file name, arm) -> narrative text, for the narrator's direct answers."""
    table = {}
    for path in glob.glob(os.path.join(run, 'generated', narrator, 'probe_inputs', '*.json')):
        for cf in json.load(open(path))['data']['counterfactuals']:
            text = narrative_field(cf.get('direct_output')) if isinstance(cf.get('direct_output'), str) else None
            if text and text.strip():
                table[(os.path.basename(path), cf['arm'])] = text
    return table


def outcomes(run, narrator, judge, recon_condition, recourse_condition):
    """(source, arm) -> probe outcomes of one narrator under one judge."""
    from scripts.narr_rescore import load_inputs, rescore
    inputs = load_inputs(run, narrator)
    table = defaultdict(dict)
    base = os.path.join(run, 'probes', narrator, judge, '*')
    for path in glob.glob(os.path.join(base, 'reconstruction', recon_condition, '*.json')):
        record = json.load(open(path))
        source = os.path.basename(record['source'])
        for cf in record['counterfactuals']:
            row = table[(source, cf.get('arm'))]
            if cf['status'] == 'success':
                row['recon_strict_edges_f1'] = cf['scores']['edges']['f1']
            truth, feature_map, directed = inputs.get((source, cf.get('arm')), (None, {}, False))
            if cf['status'] in ('success', 'judge_unparsed') and truth is not None:
                scores, _ = rescore(cf.get('judge_output'), truth, feature_map, directed)
                if scores:
                    row['recon_atom_all_f1'] = scores['all']['f1']
    for path in glob.glob(os.path.join(base, 'consistency', '*', '*.json')):
        record = json.load(open(path))
        source = os.path.basename(record['source'])
        for cf in record['counterfactuals']:
            if cf['status'] == 'success' and cf.get('consistent') is not None:
                table[(source, cf.get('arm'))]['consistency_' + cf['test']] = int(bool(cf['consistent']))
    for path in glob.glob(os.path.join(base, 'recourse', recourse_condition, '*.json')):
        record = json.load(open(path))
        source = os.path.basename(record['source'])
        for cf in record['counterfactuals']:
            arm = cf.get('with_explanation')
            if isinstance(arm, dict) and cf.get('input_status', 'success') == 'success':
                table[(source, cf.get('arm'))]['recourse_with'] = int(bool(arm.get('successful')))
    return table


def spearman(x, y):
    from scipy.stats import spearmanr
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 10 or len({a for a, _ in pairs}) < 2 or len({b for _, b in pairs}) < 2:
        return None, len(pairs)
    rho = spearmanr([a for a, _ in pairs], [b for _, b in pairs]).statistic
    return (None if rho != rho else float(rho)), len(pairs)


def summarize(rows):
    probes = sorted({key for row in rows for key in row if key.startswith(('recon_', 'consistency_', 'recourse_'))})
    summary = {}
    for run in sorted({row['run'] for row in rows}):
        part = [row for row in rows if row['run'] == run]
        summary[run] = {'narratives': len(part), 'probes': {}}
        for probe in probes:
            block = {}
            for metric in METRICS:
                pooled, n = spearman([r.get(metric) for r in part], [r.get(probe) for r in part])
                within = []
                for narrator in sorted({r['narrator'] for r in part}):
                    rows_n = [r for r in part if r['narrator'] == narrator]
                    rho, _ = spearman([r.get(metric) for r in rows_n], [r.get(probe) for r in rows_n])
                    if rho is not None:
                        within.append(rho)
                block[metric] = {'pooled': pooled, 'n': n,
                                 'within_narrator_mean': sum(within) / len(within) if within else None,
                                 'narrators': len(within)}
            summary[run]['probes'][probe] = block
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run-root', action='append', required=True)
    parser.add_argument('--judge', default='gpt-oss-20b')
    parser.add_argument('--recon-condition', default='ctx-off_mode-dict')
    parser.add_argument('--recourse-condition', default='ctx-off_mode-dict_k-record')
    parser.add_argument('--rows', required=True)
    parser.add_argument('--summary', required=True)
    args = parser.parse_args(argv)
    rows = []
    for run in args.run_root:
        name = os.path.basename(os.path.normpath(run))
        for narrator in sorted(os.listdir(os.path.join(run, 'generated'))):
            texts = narratives(run, narrator)
            if not texts:
                continue
            probe = outcomes(run, narrator, args.judge, args.recon_condition, args.recourse_condition)
            for arm in sorted({a for _, a in texts}):
                keys = sorted(k for k in texts if k[1] == arm)
                words = [tokens(texts[k]) for k in keys]
                scores = self_bleu(words)
                for key, w, sb in zip(keys, words, scores):
                    rows.append({'run': name, 'narrator': narrator, 'arm': arm, 'source': key[0],
                                 'tokens': len(w), 'distinct_1': distinct(w, 1), 'distinct_2': distinct(w, 2),
                                 'mtld': mtld(w), 'self_bleu': sb, **probe.get(key, {})})
    with open(args.rows, 'w') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')
    summary = summarize(rows)
    with open(args.summary, 'w') as handle:
        json.dump({'judge': args.judge, 'recon_condition': args.recon_condition,
                   'recourse_condition': args.recourse_condition, 'runs': summary}, handle, indent=2)
    print(len(rows), 'narratives;', 'rows in', args.rows, '| summary in', args.summary)


if __name__ == '__main__':
    main()
