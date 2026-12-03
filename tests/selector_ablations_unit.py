#!/usr/bin/env python3
"""The two selector ablations of step G (docs/v2/RUNS.md, 2026-12-03).

* attribute-free selector: ``structural_only`` (scripts/pretrain_selector_v3.py) turns a collected feature row, built
  from node vectors [attributes | 7 metrics], into exactly the row a selector fed with the metrics alone computes, so
  its checkpoints come from the existing collections;
* heuristic order: with ``fixed_scores`` the selector's trial order follows the given scores (no network), through
  its own standardisation, sweep temperature and Plackett-Luce sampling.

    python tests/selector_ablations_unit.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'scripts')))

from src.explainer.future.metaheuristic.Tagging.OnlineSelectorV2 import OnlineNNEdgeSelectorV2  # noqa: E402
from pretrain_selector_v3 import structural_only  # noqa: E402


def base_graph(rng, n):
    a = np.triu((rng.random((n, n)) < 0.3).astype(float), 1)
    return a + a.T


def test_structural_only():
    rng = np.random.default_rng(0)
    n, d, m = 12, 5, 7
    x, metrics, adj = rng.normal(size=(n, d)).astype(np.float32), rng.random((n, m)).astype(np.float32), base_graph(rng, n)
    full = OnlineNNEdgeSelectorV2(k=d + m, seed=0)
    full.set_node_vectors(np.concatenate([x, metrics], 1)); full.set_base_graph(adj)
    reduced = OnlineNNEdgeSelectorV2(k=m, seed=0)
    reduced.set_node_vectors(metrics); reduced.set_base_graph(adj)
    solution = {(0, 3), (2, 5), (1, 7)}
    pairs = np.array([(0, 3), (4, 9), (2, 11), (6, 8)])
    rows = full._pair_features(pairs, full._snapshot(solution))
    want = reduced._pair_features(pairs, reduced._snapshot(solution))
    got = structural_only(rows, d + m, m)
    assert got.shape == want.shape == (len(pairs), reduced.input_dim), (got.shape, want.shape)
    assert torch.allclose(got, want, atol=1e-5), float((got - want).abs().max())


def test_fixed_scores_order():
    rng = np.random.default_rng(1)
    n = 10
    sel = OnlineNNEdgeSelectorV2(k=3, seed=0, exploration_prob=0.0, score_standardise=True, sweep_temp=0.25,
                                 sample_temp=4.0, tabu=True)
    sel.set_node_vectors(rng.random((n, 3))); sel.set_base_graph(base_graph(rng, n))
    w = rng.normal(size=(n, n)); w = (w + w.T) / 2
    sel.fixed_scores = {"add": w, "remove": -w}
    solution = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.4]
    for mode, sign in (("remove", -1.0), ("add", 1.0)):
        order, _, _ = sel.get_trial_order(mode, solution, seed=3, sweep=True)
        scores = np.array([sign * w[u, v] for u, v in order])
        corr = np.corrcoef(np.arange(len(scores)), scores)[0, 1]
        assert corr < -0.8, (mode, corr)          # the highest scores come first
    logits = sel._score("add", np.array([(0, 1), (2, 3)]), sel._snapshot(set()))
    assert np.allclose(logits, np.repeat(np.array([[w[0, 1]], [w[2, 3]]], np.float32), sel.n_heads, axis=1))


if __name__ == "__main__":
    test_structural_only()
    test_fixed_scores_order()
    print("ok")
