"""Score the saved Reconstruction answers of a narrative matrix again, at atom level.

Reads <run>/probes/<narrator>/<judge>/<hash>/reconstruction/<condition>/*.json and the
narrator's probe inputs (for the truth), and writes one row per counterfactual with
both scores: the strict one stored by the probe (column and exact numeric transition)
and the atom-level one of src/utils/semantic_features.py (edges as in the strict score,
feature edits as atom events, coordinates and indices out). No model is called.

    python scripts/narr_rescore.py --run-root RUN [--run-root RUN ...] --output rows.jsonl
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.probe_common import read_object, validate_delta  # noqa: E402
from src.utils.reconstruction_metrics import score_delta  # noqa: E402
from src.utils import semantic_features as sf  # noqa: E402

STRUCTURE = ('nodes_added', 'nodes_removed', 'edges_added', 'edges_removed')


def load_inputs(run, narrator):
    """(source file name, arm) -> (truth, feature_map, directed) for one narrator of a run."""
    table = {}
    for path in glob.glob(os.path.join(run, 'generated', narrator, 'probe_inputs', '*.json')):
        data = json.load(open(path))['data']
        for cf in data['counterfactuals']:
            directed = bool((cf.get('input') or {}).get('directed', False))
            table[(os.path.basename(path), cf['arm'])] = (cf.get('truth'), data.get('feature_map') or {}, directed)
    return table


def rescore(judge_output, truth, feature_map, directed):
    """Atom-level scores of one answer, or (None, reason) when even the lenient reading fails."""
    try:
        obj = read_object(judge_output)
        structure = validate_delta({key: obj.get(key, []) for key in STRUCTURE}, directed, strict=False)
        predicted = sf.answer_events(obj.get('features_changed', []), feature_map)
    except (ValueError, TypeError) as exc:
        return None, str(exc)
    truth_structure = {key: truth.get(key, []) for key in STRUCTURE}
    edges = score_delta(truth_structure, structure, directed)['edges']
    events = sf.f1(sf.truth_events(truth, feature_map), predicted)
    truth_edges = {('+',) + tuple(sorted(e)) for e in truth.get('edges_added', [])} | \
                  {('-',) + tuple(sorted(e)) for e in truth.get('edges_removed', [])}
    pred_edges = {('+',) + tuple(e) for e in structure['edges_added']} | {('-',) + tuple(e) for e in structure['edges_removed']}
    overall = sf.f1(truth_edges | {('f',) + e for e in sf.truth_events(truth, feature_map)},
                    pred_edges | {('f',) + e for e in predicted})
    return {'edges': edges, 'atoms': events, 'all': overall,
            'n_truth_atoms': len(sf.truth_events(truth, feature_map)), 'n_pred_atoms': len(predicted)}, None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run-root', action='append', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    rows = []
    for run in args.run_root:
        for narrator in sorted(os.listdir(os.path.join(run, 'probes'))):
            inputs = load_inputs(run, narrator)
            for path in glob.glob(os.path.join(run, 'probes', narrator, '*', '*', 'reconstruction', '*', '*.json')):
                parts = Path(path).parts
                judge, condition = parts[-5], parts[-2]
                record = json.load(open(path))
                source = os.path.basename(record['source'])
                for cf in record['counterfactuals']:
                    row = {'run': os.path.basename(os.path.normpath(run)), 'narrator': narrator, 'judge': judge,
                           'condition': condition, 'id': record['id'], 'arm': cf.get('arm'),
                           'strict_status': cf['status'],
                           'strict_edges_f1': ((cf.get('scores') or {}).get('edges') or {}).get('f1'),
                           'strict_features_f1': ((cf.get('scores') or {}).get('features_changed') or {}).get('f1')}
                    truth, feature_map, directed = inputs.get((source, cf.get('arm')), (None, {}, False))
                    if cf['status'] in ('success', 'judge_unparsed') and truth is not None:
                        scores, reason = rescore(cf.get('judge_output'), truth, feature_map, directed)
                        row['atom_status'] = 'success' if scores else 'judge_unparsed'
                        if scores:
                            row.update(atom_edges_f1=scores['edges']['f1'], atom_features_f1=scores['atoms']['f1'],
                                       atom_features_precision=scores['atoms']['precision'],
                                       atom_features_recall=scores['atoms']['recall'], atom_all_f1=scores['all']['f1'],
                                       n_truth_atoms=scores['n_truth_atoms'], n_pred_atoms=scores['n_pred_atoms'])
                        else:
                            row['atom_error'] = reason
                    else:
                        row['atom_status'] = cf['status']
                    rows.append(row)
    with open(args.output, 'w') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')
    print(len(rows), 'rows written to', args.output)


if __name__ == '__main__':
    main()
