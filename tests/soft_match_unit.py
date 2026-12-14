"""The soft matcher of feature names (src/utils/soft_match.py), on names judges really wrote (6 December)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import semantic_features as sf  # noqa: E402
from src.utils import soft_match as sm  # noqa: E402

AIDS = {'chem': 0, 'charge': 1, 'x': 2, 'y': 3, 'C': 4, 'O': 5, 'N': 6, 'Cl': 7}
BBBP = {'Idx': 0, 'AtomicNum': 1, 'FormalCharge': 2, 'NumExplicitHs': 3, 'IsAromatic': 4, 'CHI_UNSPECIFIED': 5,
        'S': 6, 'SP': 7, 'SP2': 8, 'SP3': 9}


class SoftMatch(unittest.TestCase):
    def test_element_as_the_name(self):
        for name in ('Oxygen', 'oxygen', 'Oxygen (O)', 'O=1.0', 'O'):
            self.assertEqual(sm.element_name(name), 'O', name)
        self.assertEqual(sm.element_name('N=1'), 'N')
        self.assertIsNone(sm.element_name('chemical identity'))
        self.assertIsNone(sm.element_name('C/O counts'))

    def test_rules(self):
        self.assertEqual(sm.by_rules('atomic type', AIDS), ('element', None))
        self.assertEqual(sm.by_rules('chemical_identity', AIDS), ('element', None))
        self.assertEqual(sm.by_rules('Oxygen (O)', AIDS), ('element', 'O'))
        self.assertEqual(sm.by_rules('atomic coordinates', AIDS), (None, 'dropped'))
        self.assertEqual(sm.by_rules('x-coordinate', AIDS), (None, 'dropped'))
        self.assertEqual(sm.by_rules('SP3 hybridization', BBBP), ('hybridization', 'SP3'))
        self.assertEqual(sm.by_rules('sp_state', BBBP), ('hybridization', None))
        self.assertEqual(sm.by_rules('CHI', BBBP), ('chirality', None))
        self.assertEqual(sm.by_rules('ChiState', BBBP), ('chirality', None))
        self.assertEqual(sm.by_rules('IsAromaticity', BBBP), ('aromatic', None))
        # Words of two kinds: ambiguous, and final.
        self.assertEqual(sm.by_rules('hybridization/aromaticity', BBBP), (None, 'ambiguous'))
        self.assertEqual(sm.by_rules('CHI_SP3', BBBP), (None, 'ambiguous'))
        self.assertEqual(sm.by_rules('C/O counts', AIDS), (None, None))
        self.assertEqual(sm.by_rules('valency', AIDS), (None, None))

    def test_embedding_table_needs_threshold_and_margin(self):
        table = {'chemical counts': {'kind': 'hydrogens', 'similarity': 0.56, 'second_kind': 'element', 'second_similarity': 0.53},
                 'nuclear kind': {'kind': 'element', 'similarity': 0.81, 'second_kind': 'charge', 'second_similarity': 0.75},
                 'heavy atom kind': {'kind': 'element', 'similarity': 0.78, 'second_kind': 'dropped', 'second_similarity': 0.40},
                 'hybridization/aromaticity': {'kind': 'aromatic', 'similarity': 0.9, 'second_kind': 'hybridization', 'second_similarity': 0.2}}
        resolver = sm.Resolver(table, tau=0.7, margin=0.1)
        self.assertEqual(resolver('chemical counts', AIDS), ('unknown', None))           # below tau
        self.assertEqual(resolver('nuclear kind', AIDS), ('unknown', None))     # margin 0.06
        self.assertEqual(resolver('heavy atom kind', AIDS), ('element', None))
        self.assertEqual(resolver('hybridization/aromaticity', BBBP), ('unknown', None))  # the rules' ambiguity wins
        self.assertEqual(resolver('Oxygen', AIDS), ('element', 'O'))
        self.assertEqual(resolver.counts, {'rules': 1, 'ambiguous': 1, 'embedding': 1, 'unresolved': 2})
        self.assertEqual(sm.Resolver(table, tau=0.5, margin=0.0)('chemical counts', AIDS), ('hydrogens', None))

    def test_atom_events_with_and_without_the_resolver(self):
        answer = [{'node': 3, 'feature': 'Oxygen', 'from': 0, 'to': 1},
                  {'node': 3, 'feature': 'Carbon', 'from': 1, 'to': 0},
                  {'node': 5, 'feature': 'atomic coordinates', 'from': [1, 2], 'to': [3, 4]},
                  {'node': 7, 'feature': 'atomic type', 'from': 'C', 'to': 'N'}]
        truth = {'features_changed': [{'node': 3, 'feature': 'C', 'from': 1.0, 'to': 0.0},
                                      {'node': 3, 'feature': 'O', 'from': 0.0, 'to': 1.0},
                                      {'node': 7, 'feature': 'C', 'from': 1.0, 'to': 0.0},
                                      {'node': 7, 'feature': 'N', 'from': 0.0, 'to': 1.0}]}
        expected = {('element', 3, 'O'), ('element', 7, 'N')}
        self.assertEqual(sf.truth_events(truth, AIDS), expected)
        strict = sf.answer_events(answer, AIDS)
        self.assertNotIn(('element', 3, 'O'), strict)
        self.assertEqual(sf.f1(expected, strict)['f1'], 0.0)
        soft = sf.answer_events(answer, AIDS, sm.Resolver())
        self.assertEqual(soft, expected)
        self.assertEqual(sf.f1(expected, soft)['f1'], 1.0)

    def test_node_identifiers_are_never_soft(self):
        answer = [{'node': 4, 'feature': 'Oxygen', 'from': 0, 'to': 1}]
        self.assertEqual(sf.answer_events(answer, AIDS, sm.Resolver()), {('element', 4, 'O')})
        self.assertEqual(sf.f1({('element', 3, 'O')}, {('element', 4, 'O')})['f1'], 0.0)


if __name__ == '__main__':
    unittest.main()
