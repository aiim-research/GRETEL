"""Surface metrics of scripts/narr_surface.py on texts whose values are known by hand."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import narr_surface as ns  # noqa: E402


class SurfaceMetrics(unittest.TestCase):
    def test_tokens_are_lowercase_words_and_numbers(self):
        self.assertEqual(ns.tokens('Edge (3, 14) was REMOVED; the N-O bond.'),
                         ['edge', '3', '14', 'was', 'removed', 'the', 'n', 'o', 'bond'])

    def test_distinct(self):
        words = 'a b a b c'.split()
        self.assertAlmostEqual(ns.distinct(words, 1), 3 / 5)
        self.assertAlmostEqual(ns.distinct(words, 2), 3 / 4)   # ab ba ab bc
        self.assertIsNone(ns.distinct(['a'], 2))

    def test_mtld_of_a_repeated_word_and_of_a_text_without_repetition(self):
        # "a a a a": the TTR is 1/2 at the second token (<= 0.72): two full factors in each direction.
        self.assertAlmostEqual(ns.mtld(['a'] * 4), 2.0)
        # All tokens distinct: no factor closes and the partial factor is 0, so MTLD is undefined.
        self.assertIsNone(ns.mtld('a b c d'.split()))

    def test_mtld_partial_factor(self):
        # "a b a c": TTR 1, 1, 2/3 (closes a factor at token 3), then "c" alone: partial factor 0.
        # Forward: 4 / 1 = 4. Backward "c a b a": 1, 1, 1, 3/4 > 0.72, partial (1 - 0.75) / 0.28.
        backward = 4 / ((1 - 0.75) / 0.28)
        self.assertAlmostEqual(ns.mtld('a b a c'.split()), (4 + backward) / 2)

    def test_bleu_identical_and_disjoint(self):
        sentence = 'the edge between nodes three and fourteen was removed'.split()
        self.assertAlmostEqual(ns.bleu(sentence, [sentence]), 1.0)
        other = 'xx yy zz ww vv uu tt ss rr'.split()
        # No match at any order: epsilon over the 9, 8, 7 and 6 n-grams, same length so no brevity penalty.
        expected = math.exp(sum(math.log(0.1 / count) for count in (9, 8, 7, 6)) / 4)
        self.assertAlmostEqual(ns.bleu(sentence, [other]), expected)
        self.assertIsNone(ns.bleu([], [sentence]))

    def test_bleu_clips_counts_and_penalizes_brevity(self):
        hypothesis = 'a a a a'.split()
        reference = 'a b c d e f g h'.split()
        # Unigram precision clipped to 1/4; no bigram to 4-gram match: epsilon over 3, 2 and 1 n-grams.
        expected = math.exp((math.log(1 / 4) + math.log(0.1 / 3) + math.log(0.1 / 2) + math.log(0.1 / 1)) / 4)
        self.assertAlmostEqual(ns.bleu(hypothesis, [reference]), math.exp(1 - 8 / 4) * expected)

    def test_self_bleu_is_high_for_templates(self):
        template = 'removing the edge between {} and {} breaks the cycle so the graph becomes a tree'
        templated = [ns.tokens(template.format(u, v)) for u, v in ((1, 2), (3, 4), (5, 6), (7, 8))]
        varied = [ns.tokens(t) for t in ('one cycle is broken by deleting a single link',
                                         'the molecule loses a hydroxyl group and gains permeability',
                                         'two rings merge after an aromatic carbon becomes nitrogen',
                                         'nothing in this graph changes its class label today')]
        self.assertGreater(min(ns.self_bleu(templated)), 0.5)
        self.assertLess(max(ns.self_bleu(varied)), 0.1)

    def test_spearman_needs_enough_varied_pairs(self):
        x = list(range(12))
        self.assertAlmostEqual(ns.spearman(x, x)[0], 1.0)
        self.assertIsNone(ns.spearman(x, [1] * 12)[0])
        self.assertIsNone(ns.spearman(x[:5], x[:5])[0])
        self.assertEqual(ns.spearman(x + [None], x + [3])[1], 12)


if __name__ == '__main__':
    unittest.main()
