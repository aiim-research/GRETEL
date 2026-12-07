#!/usr/bin/env python3
"""Unit checks for the atom-level Reconstruction score (src/utils/semantic_features.py and
scripts/narr_rescore.py).

Run from the repo root in the GRTL environment with either of:

    PYTHONPATH=. python tests/narr_rescore_unit.py
    PYTHONPATH=. python -m pytest tests/narr_rescore_unit.py
"""
import json

from src.utils import semantic_features as sf
from scripts.narr_rescore import rescore

BBBP = {'Idx': 0, 'AtomicNum': 1, 'FormalCharge': 2, 'NumExplicitHs': 3, 'IsAromatic': 4, 'CHI_UNSPECIFIED': 5,
        'CHI_TETRAHEDRAL_CW': 6, 'UNSPECIFIED': 14, 'S': 15, 'SP': 16, 'SP2': 17, 'SP3': 18}
AIDS = {'chem': 0, 'charge': 1, 'x': 2, 'y': 3, 'C': 4, 'O': 5, 'N': 6, 'S': 9}


def change(node, feature, old, new):
    return {'node': node, 'feature': feature, 'from': old, 'to': new}


def test_truth_collapses_one_hot_groups_and_drops_indices():
    truth = {'features_changed': [change(3, 'AtomicNum', 6.0, 7.0), change(3, 'IsAromatic', 1.0, 0.0),
                                  change(3, 'SP2', 1.0, 0.0), change(3, 'SP3', 0.0, 1.0), change(3, 'Idx', 3.0, 2.0)]}
    assert sf.truth_events(truth, BBBP) == {('element', 3, 'N'), ('aromatic', 3, 0.0), ('hybridization', 3, 'SP3')}


def test_aids_drops_coordinates_and_the_element_code():
    truth = {'features_changed': [change(1, 'chem', 1.0, 5.0), change(1, 'y', 1.25, 1.07),
                                  change(1, 'C', 1.0, 0.0), change(1, 'S', 0.0, 1.0)]}
    assert sf.truth_events(truth, AIDS) == {('element', 1, 'S')}


def test_s_is_hybridization_in_bbbp_and_sulfur_in_aids():
    assert sf.kind_of('S', BBBP) == ('hybridization', 'S')
    assert sf.kind_of('S', AIDS) == ('element', 'S')


def test_answers_with_names_synonyms_and_quoted_numbers():
    answer = [{'node': '3', 'feature': 'Hybridization', 'from': 'SP2', 'to': 'sp3'},
              {'node': 3, 'feature': 'atom type', 'from': 'Carbon', 'to': 'N'},
              {'node': 3, 'feature': 'aromaticity', 'from': 'aromatic', 'to': 'non-aromatic'}]
    assert sf.answer_events(answer, BBBP) == {('element', 3, 'N'), ('aromatic', 3, 0.0), ('hybridization', 3, 'SP3')}
    assert sf.answer_events([{'node': 1, 'feature': 'element', 'from': 'C', 'to': 'S=1.0'}], AIDS) == {('element', 1, 'S')}
    assert sf.answer_events([{'node': 1, 'feature': 'S', 'from': '0.0', 'to': '1.0'},
                             {'node': 1, 'feature': 'C', 'from': 1, 'to': 0}], AIDS) == {('element', 1, 'S')}


def test_unreadable_values_match_nothing():
    events = sf.answer_events([{'node': 2, 'feature': 'element', 'from': 'C', 'to': None},
                               {'node': 2, 'feature': 'mystery', 'from': 1, 'to': 2}], BBBP)
    assert events == {('element', 2, None), ('unknown', 2, None)}
    assert sf.f1({('element', 2, 'N')}, events)['f1'] == 0.0


def test_rescore_reads_named_answers_the_strict_parser_rejects():
    truth = {'nodes_added': [], 'nodes_removed': [], 'edges_added': [], 'edges_removed': [[0, 9]],
             'features_changed': [change(3, 'SP2', 1.0, 0.0), change(3, 'SP3', 0.0, 1.0)]}
    answer = json.dumps({'edges_added': [], 'edges_removed': [[9, 0]],
                         'features_changed': [{'node': 3, 'feature': 'hybridization', 'from': 'SP2', 'to': 'SP3'}]})
    scores, reason = rescore(answer, truth, BBBP, False)
    assert reason is None
    assert scores['edges']['f1'] == 1.0 and scores['atoms']['f1'] == 1.0 and scores['all']['f1'] == 1.0


if __name__ == '__main__':
    for name, function in list(globals().items()):
        if name.startswith('test_'):
            function()
            print('ok', name)
