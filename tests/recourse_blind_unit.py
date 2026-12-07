#!/usr/bin/env python3
"""Unit checks for Recourse's blind-domain condition (probe_common.blind_domain and the
"domain" key of a probe condition in scripts/run_paper_probes.py).

Run from the repo root in the GRTL environment with either of:

    PYTHONPATH=. python tests/recourse_blind_unit.py
    PYTHONPATH=. python -m pytest tests/recourse_blind_unit.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

from src.utils.probe_common import blind_domain  # noqa: E402
from run_paper_probes import condition_tag, validate_configuration  # noqa: E402

BBBP = ('DOMAIN:\nBBBP is a molecular dataset. The task is to predict whether the molecule crosses the barrier. '
        'Permeability is driven by physico-chemical properties, mainly lipophilicity and polar surface area.\n\n'
        'CLASSES:\n0: does not penetrate\n1: penetrates\n\n'
        'MECHANISM:\nBroadly, adding polar groups tends to reduce permeability.\n\n'
        'CONSTRAINTS:\nThe graph is undirected.\n\n')


def test_blind_domain_drops_the_mechanism_and_keeps_the_rest():
    text = blind_domain(BBBP)
    assert 'MECHANISM' not in text and 'polar groups' not in text and 'driven by' not in text
    assert 'The task is to predict whether the molecule crosses the barrier.' in text
    assert 'CLASSES:\n0: does not penetrate' in text and 'CONSTRAINTS:\nThe graph is undirected.' in text


def test_a_domain_without_mechanism_is_unchanged():
    plain = 'DOMAIN:\nA dataset.\n\nCLASSES:\n0: a\n1: b\n\n'
    assert blind_domain(plain) == plain


def test_tags_of_existing_conditions_do_not_change():
    assert condition_tag({'context': 'off', 'mode': 'dict', 'budget': 'record'}) == 'ctx-off_mode-dict_k-record'
    assert condition_tag({'context': 'off', 'mode': 'dict', 'budget': 'record', 'domain': 'full'}) == 'ctx-off_mode-dict_k-record'
    assert condition_tag({'budget': 'record', 'domain': 'blind'}) == 'ctx-off_mode-dict_k-record_domain-blind'


def test_blind_is_only_for_recourse_and_full_and_blind_can_coexist():
    recourse = {'probes': {'recourse': {'conditions': [{'budget': 'record'}, {'budget': 'record', 'domain': 'blind'}]}}}
    validate_configuration(recourse, ['recourse'])
    for bad in ({'probes': {'reconstruction': {'conditions': [{'domain': 'blind'}]}}},
                {'probes': {'recourse': {'conditions': [{'budget': 'record', 'domain': 'other'}]}}},
                {'probes': {'recourse': {'conditions': [{'budget': 'record', 'domain': 'blind'},
                                                        {'budget': 'record', 'domain': 'blind'}]}}}):
        try:
            validate_configuration(bad, list(bad['probes']))
        except ValueError:
            continue
        raise AssertionError(f'accepted {bad}')


if __name__ == '__main__':
    for name, function in list(globals().items()):
        if name.startswith('test_'):
            function()
            print('ok', name)
