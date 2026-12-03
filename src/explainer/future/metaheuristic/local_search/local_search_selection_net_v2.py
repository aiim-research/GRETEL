"""Bounded Local Search guided by the online edge selector, version 2.

Same search skeleton and strategy ordering as ``local_search_selection_net.py`` (remove first, then
swap, then add on a reduced solution, first-improvement acceptance, oracle budget), so that results
are comparable with the thesis runs and with the ordering ablation of the paper. What changes is how
the selector is fed and queried (see ``Tagging/OnlineSelectorV2.py``):

* dense soft labels from ``oracle.predict_proba`` (probability mass on a class other than the
  original one), at no extra oracle-call cost,
* listwise (softmax) updates over the moves tried in the same context, with logQ correction,
* per-edge labels from single-edge trials, replay buffer, Thompson-sampling exploration,
* correct context for the end-of-run positives (the added edges are scored in the context
  ``best \\ added``, not ``best``),
* the whole ``minimize`` call runs under the per-dataset checkpoint lock, so parallel workers do
  not overwrite each other's updates,
* ``selector_mode: "random"`` runs the identical skeleton with uniform proposals and no learning
  (the controlled ablation), and ``seed`` makes the run reproducible,
* ``selector_mode: "frozen"`` proposes with the untrained network (the same seeded initialisation a
  cold ``learned`` run starts from, rebuilt for every instance) and never updates or saves it, so
  ``learned`` against ``frozen`` isolates what online training adds to the search,
* ``method_policy`` and ``skip_swap`` change the LBS skeleton (not used by the selector study, which
  keeps the skeleton fixed); ``init_checkpoint`` starts the selector from an offline-pretrained checkpoint; and
  ``collect_examples`` dumps every scored (context, move, label) example to a file so a selector can
  be pretrained offline on instances disjoint from the evaluation ones.
* ``feature_substitutions`` (opt-in, protocol v2) adds BLS-F's node-feature substitutions to the search
  space: every node whose features differ in the seed contributes one edit "node i takes the seed's
  feature vector" (ids from ``EPlus``), next to the edge edits, each counting one. The selector keeps
  scoring edges only: substitutions enter every proposal (removal and addition sweeps, swaps, reductions,
  overshoot) uniformly at random, at the rate of their share of the joint pool, and never reach the
  selector's examples, so with ``selector_mode: "random"`` the search is BLS-F's on this skeleton. No
  global attribute methods (``attributed`` is ignored).
* ``selector_mode: "prior"`` (the heuristic-order ablation of the selector paper, 2026-12-03) ranks the edges with
  a fixed data-driven score instead of the network: DBS's type-pair prior (``prior_order``: ``node_type`` and
  ``normalize``, as in DBS; src/explainer/future/utils/data_driven_priors.py), w(i, j) = D⁺ - D⁻ of the types of
  i and j where the input has the edge and D⁻ - D⁺ where it has not, i.e. how much toggling the pair moves the
  graph away from the input's class in the fold's training graphs. An addition to the solution toggles the pair
  (score w), a removal undoes the toggle (score -w), so both orders try first what the prior expects to keep the
  counterfactual. The scores go through the selector's own acquisition (standardisation, sweep and sample
  temperatures, Plackett-Luce sampling, exploration floor, tabu); no learning, no checkpoint.
* ``selector_node_features: false`` (opt-in) feeds the selector the seven structural node metrics only, without
  the node's attributes (the attribute-free ablation; its checkpoints come from the same collections with the
  attribute columns dropped, ``scripts/pretrain_selector_v3.py --structural``).
"""

from __future__ import annotations

import json
import os
import random

import numpy as np
import torch
from filelock import FileLock

from src.dataset.instances.base import DataInstance
from src.dataset.instances.graph import GraphInstance
from src.explainer.future.meta.minimizer.base import ExplanationMinimizer
from src.explainer.future.metaheuristic.Tagging.OnlineSelectorV2 import OnlineNNEdgeSelectorV2
from src.explainer.future.metaheuristic.Tagging.selector_monitor import SelectorMonitor
from src.explainer.future.metaheuristic.Tagging.vectors_builder import VectorsBuilder
from src.explainer.future.metaheuristic.local_search.cache import FixedSizeCache
from src.explainer.future.metaheuristic.local_search.attribute_methods import build_methods, SEVEN_METHODS
from src.explainer.future.metaheuristic.manipulation.methods import (
    average_smoothing, feature_aggregation, heat_kernel_diffusion, identity,
    laplacian_regularization, random_walk_diffusion, weighted_smoothing,
)
from src.future.explanation.local.graph_counterfactual import LocalGraphCounterfactualExplanation
from src.utils.comparison import get_edge_differences
from src.utils.seeding import set_deterministic, set_seed


class BinaryModelV2:
    """Wraps the oracle and exposes (flipped, p_cf) per query, where p_cf is the probability mass
    the oracle assigns to any class other than the original one. One oracle call per query, exactly
    like ``BinaryModel.classify`` (``predict`` and ``predict_proba`` both count once)."""

    def __init__(self, oracle, instance: GraphInstance, dense: bool = True):
        self.oracle = oracle
        self.dense = dense
        self.initial = int(oracle.predict(instance))

    @staticmethod
    def _to_probs(out) -> np.ndarray:
        try:
            import torch
            if isinstance(out, torch.Tensor):
                out = out.detach().cpu().numpy()
        except ImportError:  # pragma: no cover
            pass
        arr = np.asarray(out, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return arr
        if (arr < 0).any() or abs(arr.sum() - 1.0) > 1e-3:
            z = arr - arr.max()
            e = np.exp(z)
            arr = e / e.sum()
        return arr

    def classify(self, graph: GraphInstance) -> tuple[bool, float]:
        if not self.dense:
            flipped = int(self.oracle.predict(graph)) != self.initial
            return flipped, (1.0 if flipped else 0.0)
        probs = self._to_probs(self.oracle.predict_proba(graph))
        if probs.size == 0:
            flipped = int(self.oracle.predict(graph)) != self.initial
            return flipped, (1.0 if flipped else 0.0)
        label = int(np.argmax(probs))
        flipped = label != self.initial
        p_cf = 1.0 - float(probs[self.initial]) if self.initial < probs.size else 0.0
        if flipped:
            return True, 1.0
        return False, float(min(p_cf, 0.49))


class LocalSearch(ExplanationMinimizer):

    def check_configuration(self):
        super().check_configuration()
        p = self.local_config['parameters']
        p.setdefault('neigh_factor', 4)
        p.setdefault('runtime_factor', 4)
        p.setdefault('max_runtime', 50)
        p.setdefault('max_neigh', 30)
        p.setdefault('attributed', False)
        p.setdefault('max_oracle_calls', 10000)

    def init(self):
        super().init()
        self.logger = self.context.logger
        p = self.local_config['parameters']
        self.neigh_factor = p['neigh_factor']
        self.runtime_factor = p['runtime_factor']
        self.max_runtime = p['max_runtime']
        self.max_neigh = p['max_neigh']
        self.feature_subs = bool(p.get('feature_substitutions', False))
        self.attributed = p['attributed'] and not self.feature_subs
        self.feature_targets = {}                                       # substitution id -> (node, value)
        self.max_oracle_calls = p['max_oracle_calls']
        self.recompute_features = p.get('recompute_features', True)
        self.seed = p.get('seed', None)
        set_seed(self.seed)
        # Opt-in (read with .get, so the fleet's configs keep their hash): deterministic PyTorch on one CPU thread,
        # to test whether the three folds of arm D that did not reproduce come from multithreaded float sums
        # (arm E, docs/v2/RUNS.md).
        if p.get('deterministic', False):
            set_deterministic()

        # v2 knobs
        self.selector_mode = p.get('selector_mode', 'learned')          # learned | frozen | random | prior
        if self.selector_mode not in ('learned', 'frozen', 'random', 'prior'):
            raise ValueError(f"unknown selector_mode {self.selector_mode!r}")
        self.prior_order = p.get('prior_order')                          # selector_mode "prior": DBS's type-pair prior
        if self.selector_mode == 'prior' and not self.prior_order:
            raise ValueError('selector_mode "prior" needs prior_order (node_type, normalize)')
        self.selector_node_features = bool(p.get('selector_node_features', True))
        self.dense_reward = bool(p.get('dense_reward', True))
        self.flush_every = int(p.get('flush_every', 10))
        self.p_neg_keep = float(p.get('p_neg_keep', 0.3))               # multi-edge failures kept for BCE
        self.p_neg_keep_swap = float(p.get('p_neg_keep_swap', 0.15))    # swap failures (ambiguous credit)
        self.max_listwise_negs = int(p.get('max_listwise_negs', 24))
        self.adaptive_trials = bool(p.get('adaptive_trials', True))
        # v2b: ranked block removal with adaptive block size (x2 on success), descending ladder to 1
        self.block_removal = bool(p.get('block_removal', False))
        self.block_init = int(p.get('block_init', 8))
        # v2b: alternate ranked windows with uniformly random blocks in the removal rungs, so an
        # uninformative or adversarial ranking can never do worse than plain LBS on that sweep
        self.block_random_mix = bool(p.get('block_random_mix', False))
        self.block_size = self.block_init
        # v2b: which swap outcomes feed the selector (add credit in a swap is ambiguous)
        self.swap_record_add = bool(p.get('swap_record_add', True))
        self.swap_record_remove = bool(p.get('swap_record_remove', True))
        self.flush_every_add = int(p.get('flush_every_add', p.get('flush_every', 10)))
        # v2b: like plain LBS, a failed outer iteration does not end the instance while n > 0 and the
        # global oracle budget is not exhausted (v1/v2 quit after the first failed outer iteration)
        self.retry_outer = bool(p.get('retry_outer', False))
        # v2c: explicit per-outer-iteration budget shares per phase (fractions of the local budget
        # max_oracle_calls * local_budget_frac). A phase that exhausts its share yields to the next one
        # instead of starving it (in v2/v2b the (-) sweep could eat the whole local budget).
        self.phase_budget = p.get('phase_budget', None)   # e.g. {"remove": 0.5, "swap": 0.25, "add": 0.25}
        self.local_budget_frac = float(p.get('local_budget_frac', 0.2))
        # v2c: shrink the block size after a removal sweep with no success (block grows only from successes)
        self.block_shrink_on_fail = bool(p.get('block_shrink_on_fail', False))
        # v2c: weight of block (multi-edge) removal examples relative to single-edge ones
        self.block_example_weight = float(p.get('block_example_weight', 1.0))
        # v2d: choose removal rung sizes with a Thompson-sampling bandit over {1,2,4,...}: value of a
        # size = edges removed per trial (size * P(success)); rung 1 is always tried. Stats persist
        # across the instances of the run. Replaces the doubling ladder when set.
        self.block_policy = p.get('block_policy', 'ladder')          # ladder | bandit | unlock
        self.unlock_min_trials = int(p.get('unlock_min_trials', 6))
        self.unlock_rate = float(p.get('unlock_rate', 0.5))
        # v2e: the single-edge rung uses whatever remains of the remove share instead of a fixed count
        self.fill_remove_share = bool(p.get('fill_remove_share', False))
        self.bandit_max_rungs = int(p.get('bandit_max_rungs', 3))
        self.bandit_min_value = float(p.get('bandit_min_value', 0.0))   # a block rung needs size*p_hat above this
        self.bandit_block_trials = int(p.get('bandit_block_trials', 0))  # 0 = schedule default
        self.rung_stats = {}                                         # size -> [successes, trials]
        # rung_stats_scope "run" (default): block statistics accumulate over all instances of the run, so
        # on a dataset where single removals mostly fail (PROTEINS, 37 %) blocks stay locked even on the
        # easy instances; "instance": reset at the start of every instance, so blocks unlock wherever
        # single removals keep working there and the search removes several edges per step
        self.rung_stats_scope = p.get('rung_stats_scope', 'run')
        # v3
        self.method_policy = p.get('method_policy', 'all')           # all | thompson
        self.method_max = int(p.get('method_max', 2))
        self.method_beta = None                                      # per method [successes, failures]
        self.skip_swap = bool(p.get('skip_swap', False))
        self.init_checkpoint = p.get('init_checkpoint')
        self.collect_path = p.get('collect_examples')
        # collect_ids (opt-in, with collect_examples): every collected example also carries the (u, v) pairs of
        # its context and of its move, and the instance ends with a 'final' record (initial and final solution),
        # so that offline studies can rebuild blocks and label each edit by whether it survives in the final cf.
        self.collect_ids = bool(p.get('collect_ids', False))
        # overshoot: when a removal sweep finds nothing, try removing many edges at once, as plain LBS
        # does on every sweep (uniformly random blocks of increasing size, ``overshoot_trials`` per size).
        # Done once per search state, so retries never repeat it and the selector's stopping criterion
        # stays: once it stops, nothing small or large could be removed. It may spend beyond the removal
        # share of the iteration, up to ``overshoot_budget_frac`` of the total budget per state.
        self.overshoot = bool(p.get('overshoot', False))
        self.overshoot_trials = int(p.get('overshoot_trials', self.neigh_factor ** 3))
        self.overshoot_budget_frac = float(p.get('overshoot_budget_frac', 0.5))
        # "linear": plain-LBS sizes 2, 2+step, ... (ascending); "geometric": |S|/2, |S|/4, ..., 2
        # (descending, the largest reductions first, about log2|S| sizes, so a converged state costs
        # a few hundred calls instead of thousands)
        self.overshoot_sizes = p.get('overshoot_sizes', 'linear')
        self.overshoot_ratio = float(p.get('overshoot_ratio', 0.5))   # geometric: next size = size * ratio
        # "random": uniform blocks (plain LBS); "ranked": each block is the head of a fresh sample of the
        # selector's ranking at the sampling temperature, i.e. varied blocks biased to promising edges
        self.overshoot_compose = p.get('overshoot_compose', 'random')
        # overshoot_fallback: while the instance has had no improvement at all, the ranking is evidently
        # not working here, so the overshoot uses the plain-LBS depth (linear sizes, neigh_factor^3
        # trials each); after the first improvement it uses the configured (cheaper) schedule
        self.overshoot_fallback = bool(p.get('overshoot_fallback', False))
        # overshoot_fallback_uniform: in that fallback the blocks are uniformly random, exactly plain LBS,
        # instead of near-miss weighted. When no single removal keeps the counterfactual (PROTEINS fold 1
        # id 275, fold 2 id 236), the near-miss weights keep proposing similar blocks and the whole
        # fallback fails, while plain LBS's uniform blocks of the same sizes succeed within a few hundred
        # calls
        self.overshoot_fallback_uniform = bool(p.get('overshoot_fallback_uniform', False))
        # stuck_swap_add: once removal is exhausted in a state (sweep and overshoot found nothing), the
        # rest of that outer iteration belongs to swap and add, half of the local budget each, instead of
        # the productivity-based shares, which leave them about 5 % each since they rarely succeed
        self.stuck_swap_add = bool(p.get('stuck_swap_add', False))
        # near_miss: every failed single-edge removal still returns the counterfactual-class probability;
        # the edges whose removal came closest to a flip are sampled first (softmax of the standardised
        # probability at near_miss_temp, mixed with near_miss_eps uniform) for the removal part of swaps
        # and for the overshoot blocks, instead of uniformly
        self.near_miss = bool(p.get('near_miss', False))
        self.near_miss_temp = float(p.get('near_miss_temp', 0.5))
        self.near_miss_eps = float(p.get('near_miss_eps', 0.3))
        self.collected = []
        # v2d: phase shares follow observed productivity (successes per call), with a floor
        self.adaptive_phase_budget = bool(p.get('adaptive_phase_budget', False))
        self.phase_share_floor = float(p.get('phase_share_floor', 0.1))
        self.phase_prod = {"remove": 0.02, "swap": 0.01, "add": 0.01}
        # v2d: try node-feature manipulation methods in order of past success (attributed mode)
        self.adaptive_method_order = bool(p.get('adaptive_method_order', False))
        self.method_success = None
        self.lock_whole_minimize = bool(p.get('lock_whole_minimize', True))
        self.model_dir = p.get('model_dir', 'models')
        self.model_tag = p.get('model_tag', 'v2')
        self.selector_kwargs = dict(p.get('selector', {}))
        self.monitor_log_every = int(p.get('monitor_log_every', 200))
        self.monitor_dir = p.get('monitor_dir', 'lab/output/selector_logs')
        self.monitor = None
        # trace (opt-in, 2026-11-10): one JSON line per instance in <monitor_dir>/trace_<model_tag>_<dataset>_f<fold>.jsonl
        # with the best solution's edge edits, substitutions and feature cost after every accepted move, and the
        # edges and substitutions proposed per mode. Consumes no randomness: a traced run is the untraced one.
        self.trace = bool(p.get('trace', False))
        self.node_metrics = p.get('node_metrics', [
            "degree", "local_clustering", "triangle_count", "coreness",
            "avg_neighbor_degree", "ego_density", "pagerank",
        ])

        # Attribute strategies by name (attribute_methods.py); opt-in and hash-stable: without the
        # parameter, the seven this module always evaluated, in the same order.
        self.methods = build_methods(p.get('attribute_methods', SEVEN_METHODS))

        self.size_ema = {"remove": 1.0, "add": 1.0}
        self.learning = (self.selector_mode == 'learned')                 # updates and saves the selector
        self.use_model = self.selector_mode in ('learned', 'frozen', 'prior')   # proposals come from scores

    # ------------------------------------------------------------------ entry

    def minimize(self, explaination: LocalGraphCounterfactualExplanation) -> DataInstance:
        instance = explaination.input_instance
        self.G = instance
        self.N = instance.num_nodes
        self.E = instance.num_edges
        self.EPlus = int((self.N * (self.N - 1)) / 2)

        self.M = BinaryModelV2(self.oracle, instance, dense=self.dense_reward)

        self.labels = [(i, j) for i in range(self.N - 1) for j in range(i + 1, self.N)]
        self.label_to_id = {uv: idx for idx, uv in enumerate(self.labels)}

        metrics_features = VectorsBuilder(self.node_metrics, self.G.data).X
        node_features = np.asarray(instance.node_features, dtype=np.float32)
        if node_features.ndim == 1:
            node_features = node_features.reshape(self.N, -1)
        if self.selector_node_features:
            total_features = np.concatenate((node_features, metrics_features), axis=1).astype(np.float32)
        else:
            total_features = np.asarray(metrics_features, dtype=np.float32)   # the structural metrics only
        k = total_features.shape[1]

        min_ctf = explaination.counterfactual_instances[0]
        self.feature_targets = {}
        if self.feature_subs and len(min_ctf.data) != len(instance.data):
            self.logger.info("Seed not in the input's frame, returned as it is")
            self._write_trace({"status": "out_of_frame"})
            return min_ctf
        _, diff_matrix = get_edge_differences(self.G, min_ctf)
        coords = np.where(diff_matrix == 1)
        filtered = [c for c in zip(coords[0], coords[1]) if c[0] < c[1]]
        actual = self.uv_to_id(filtered)
        if self.feature_subs:
            # one substitution per node whose features differ in the seed, numbered after the edge pairs
            x = np.asarray(instance.node_features, dtype=float).reshape(self.N, -1)
            y = np.asarray(min_ctf.node_features, dtype=float).reshape(self.N, -1)
            changed = np.nonzero(np.abs(x - y).sum(1) > 0)[0] if x.shape == y.shape else []
            seed_f = np.asarray(min_ctf.node_features)
            self.feature_targets = {self.EPlus + int(i): (int(i), np.copy(seed_f[i])) for i in changed}
            # a substitution's share of MatchedFeatureDistance (identity correspondence in the input's frame)
            self.sub_cost = {self.EPlus + int(i): float(np.linalg.norm(x[i] - y[i])) for i in changed}
            self.logger.info(f"Initial solution: {len(actual)} edge edits, {len(self.feature_targets)} substitutions")
            actual = set(actual) | set(self.feature_targets)
        if len(actual) == 0:
            self.logger.info("Initial solution size is 0")
            self._write_trace({"status": "empty"})
            return min_ctf

        path, lock_path = self.model_paths(self.dataset.name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        lock = FileLock(lock_path)

        def run():
            self.selector = self.load_or_initialize_selector(path, k)
            self.selector.set_node_vectors(total_features)
            self.selector.set_base_graph(instance.data, directed=instance.directed)
            self.cache = FixedSizeCache(capacity=500000)
            if self.monitor is None:
                self.monitor = SelectorMonitor(self.logger, self.monitor_dir, self.dataset.name, self.model_tag,
                                               self.local_config['parameters'].get('fold_id', -1),
                                               self.selector_mode, log_every=self.monitor_log_every)
            self.monitor.reset_instance(getattr(instance, 'id', None), len(actual))
            result = self.get_approximation(actual, set(actual), min_ctf)
            self.monitor.end_instance(self._final_size, self.k, self.selector,
                                      extra={"calls_remove": self.phase_calls["remove"], "calls_swap": self.phase_calls["swap"],
                                             "calls_add": self.phase_calls["add"], "succ_remove": self.phase_success["remove"],
                                             "succ_swap": self.phase_success["swap"], "succ_add": self.phase_success["add"],
                                             "accepted_block_mean": (sum(self.accepted_sizes) / len(self.accepted_sizes)) if self.accepted_sizes else float("nan"),
                                             "accepted_block_max": max(self.accepted_sizes) if self.accepted_sizes else 0,
                                             "retries": self.retries,
                                             "rung_stats": json.dumps({int(k): v for k, v in sorted(self.rung_stats.items())}),
                                             "phase_shares": json.dumps({k: round(v, 3) for k, v in (self.phase_budget or {}).items()}),
                                             "method_success": json.dumps(self.method_success),
                                             "overshoot": json.dumps({"calls": getattr(self, "overshoot_calls", 0),
                                                                      "successes": getattr(self, "overshoot_succ", [])})})
            self._flush_collected()
            if self.learning:
                self.selector.flush()
                self.selector.save(path)
                self.logger.info("[selector] " + self.selector.stats_line())
            return result

        if self.learning and self.lock_whole_minimize:
            with lock:
                return run()
        return run()

    # --------------------------------------------------------------- selector

    def model_paths(self, dataset_id: str):
        path = os.path.join(self.model_dir, f"edge_selector_{self.model_tag}_{dataset_id}.pt")
        return path, path + ".lock"

    def load_or_initialize_selector(self, path: str, k: int) -> OnlineNNEdgeSelectorV2:
        kw = dict(self.selector_kwargs)
        kw.setdefault("seed", self.seed)
        if not self.use_model:
            kw["acquisition"] = "random"
            kw["exploration_prob"] = 0.0
            return OnlineNNEdgeSelectorV2(k=k, **kw)
        if self.selector_mode == 'prior':
            # the fixed data-driven order: an untrained selector whose scores are the type-pair prior of this input
            from src.explainer.future.utils.data_driven_priors import prior_weights
            sel = self._fresh_selector(k, kw)
            params = {"prior": "type_pair", **self.prior_order}
            w = prior_weights(self.dataset, self.G, self.M.initial, params,
                              self.local_config['parameters'].get('fold_id', -1))
            w = np.asarray(w, dtype=np.float32)
            sel.fixed_scores = {"add": w, "remove": -w}
            return sel
        if self.selector_mode == 'frozen':
            if self.init_checkpoint:
                return OnlineNNEdgeSelectorV2.load(self.init_checkpoint, overrides=kw, apply_shrink_perturb=False)
            return self._fresh_selector(k, kw)
        if not os.path.exists(path) and self.init_checkpoint:
            # first instance of a pretrained run: start from the offline checkpoint, unperturbed
            sel = OnlineNNEdgeSelectorV2.load(self.init_checkpoint, overrides=kw, apply_shrink_perturb=False)
            sel.save(path)
            return sel
        if os.path.exists(path):
            try:
                sel = OnlineNNEdgeSelectorV2.load(path, overrides=kw)
                if sel.k == k:
                    return sel
                self.logger.warning("[selector] checkpoint k=%d != %d, starting a new one", sel.k, k)
            except Exception as e:
                self.logger.warning("[selector] could not load %s (%s), starting a new one", path, e)
        sel = self._fresh_selector(k, kw)
        sel.save(path)
        return sel

    def _fresh_selector(self, k: int, kw: dict) -> OnlineNNEdgeSelectorV2:
        # Seeded weight initialisation that leaves the global torch RNG untouched, so a cold learned
        # run and every frozen instance start from exactly the same network.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed if self.seed is not None else 0)
            return OnlineNNEdgeSelectorV2(k=k, **kw)

    # ------------------------------------------------------------- main loop

    def _local_cap(self) -> float:
        return self.max_oracle_calls * self.local_budget_frac

    def _budget_exceeded(self) -> bool:
        return self.k > self.max_oracle_calls or self.k_local > self._local_cap()

    def _phase_exceeded(self, phase: str) -> bool:
        """True when the global budget, the local budget, or this phase's share of it is exhausted."""
        if self._budget_exceeded():
            return True
        if not self.phase_budget:
            return False
        share = float(self.phase_budget.get(phase, 1.0))
        return self.phase_calls_iter.get(phase, 0) > share * self._local_cap()

    def _update_productivity(self) -> None:
        for ph in ("remove", "swap", "add"):
            c = self.phase_calls_iter.get(ph, 0)
            if c > 0:
                r = self.phase_succ_iter.get(ph, 0) / float(c)
                self.phase_prod[ph] = 0.7 * self.phase_prod[ph] + 0.3 * r

    def _note_success(self, mode: str, size: int) -> None:
        self.size_ema[mode] = 0.7 * self.size_ema[mode] + 0.3 * float(size)
        self.phase_succ_iter[self.phase] = self.phase_succ_iter.get(self.phase, 0) + 1
        self.phase_success[self.phase] += 1
        if mode == "remove" and self.phase == "remove":
            self.accepted_sizes.append(int(size))
        if mode == "remove" and self.block_removal:
            self.block_size = max(1, 2 * int(size))
        if self.use_model:
            self.selector.new_head()

    def _maybe_flush(self) -> None:
        if not self.learning:
            return
        for m, every in (("add", self.flush_every_add), ("remove", self.flush_every)):
            if len(self.selector.pending[m]) >= every:
                self.selector.train_step(m)

    def get_approximation(self, actual, best, min_ctf):
        self.logger.info("Initial solution size: " + str(len(actual)))
        result = min_ctf
        initial_solution = set(actual)
        n = min(self.max_runtime, self.runtime_factor * len(actual))
        self.k = 0
        self.k_local = 0
        self.block_size = self.block_init
        self.phase = "remove"
        self.phase_calls = {"remove": 0, "swap": 0, "add": 0}
        self.phase_success = {"remove": 0, "swap": 0, "add": 0}
        self.accepted_sizes = []
        self.retries = 0
        self.phase_calls_iter = {"remove": 0, "swap": 0, "add": 0}
        self.phase_succ_iter = {"remove": 0, "swap": 0, "add": 0}
        self._overshoot_done = set()
        self._initial_size = len(initial_solution)
        self._near = {}                     # edge id -> counterfactual probability of its single removal
        self._stuck_mode = False
        self._phase_budget_base = dict(self.phase_budget) if self.phase_budget else None
        if self.rung_stats_scope == "instance":
            self.rung_stats = {}
        self.overshoot_calls = 0
        self.overshoot_succ = []
        self._trace_rows = []
        self._proposed = {"remove": [0, 0], "add": [0, 0]}     # mode -> [edges, substitutions] proposed
        self._trace_best(initial_solution)

        while n > 0:
            n -= 1
            self.k_local = 0
            self._update_productivity()
            self.phase_calls_iter = {"remove": 0, "swap": 0, "add": 0}
            self.phase_succ_iter = {"remove": 0, "swap": 0, "add": 0}
            if self._stuck_mode:
                self._stuck_mode = False
                self.phase_budget = dict(self._stuck_saved) if self._stuck_saved is not None else None
            if self.adaptive_phase_budget and self.phase_budget:
                tot = sum(self.phase_prod.values()) or 1.0
                f = self.phase_share_floor
                self.phase_budget = {ph: f + (1.0 - 3 * f) * self.phase_prod[ph] / tot for ph in ("remove", "swap", "add")}
            if len(best) == 1:
                break
            if self._budget_exceeded():
                self.logger.info(f"Oracle calls limit reached, global: {self.k}, local: {self.k_local}")
                break
            found = False
            actual = best

            # ---------------- (-) removal ----------------
            neg_moves, neg_logqs = [], []
            self.phase = "remove"
            self.monitor.sweep_reset("remove")
            for s, removed, _, sol_ctx, lq, pred, rank, M in self.edge_remove(actual):
                if self._phase_exceeded("remove"):
                    break
                if self.cache.contains(s):
                    continue
                self.cache.add(s)
                found_, inst, y = self.evaluate(s)
                st = self.rung_stats.setdefault(len(removed), [0, 0]); st[1] += 1; st[0] += int(found_)
                if len(removed) == 1 and not found_:
                    self._near[next(iter(removed))] = float(y)
                self._collect("remove", sol_ctx, removed, y)
                self.selector.observe_move(self.id_to_uv(removed), y, found_)
                self.monitor.observe("remove", pred, y)
                if found_:
                    self.monitor.success("remove", rank, M)
                self.monitor.maybe_log(self.k, len(best), self.selector)
                sol_uv = self.id_to_uv(sol_ctx)
                removed_uv = self.id_to_uv(removed)
                if self.learning:
                    if found_ or len(removed) == 1 or random.random() < self.p_neg_keep:
                        self.selector.record("remove", sol_uv, removed_uv, y,
                                             weight=1.0 if len(removed) == 1 else self.block_example_weight)
                    if found_:
                        if neg_moves:
                            self.selector.update_listwise("remove", sol_uv, removed_uv, neg_moves,
                                                          neg_logq=neg_logqs, pos_logq=lq)
                        self.selector.train_step("remove")
                    else:
                        self._keep_neg(neg_moves, neg_logqs, removed_uv, lq)
                    self._maybe_flush()
                if found_:
                    found = True
                    best = s
                    actual = s
                    result = inst
                    self._trace_best(best)
                    self._note_success("remove", len(removed))
                    n = min(self.max_runtime, self.runtime_factor * len(actual))
                    break
            if found:
                self.logger.info("============> (-) Found solution with size: " + str(len(actual)) + ", calls: " + str(self.k))
                continue
            if self.overshoot and frozenset(best) not in self._overshoot_done:
                self._overshoot_done.add(frozenset(best))
                # the overshoot has its own budget: it must not use up the iteration's local budget,
                # or the swap and add phases that follow would never run
                k_local0, rem_iter0 = self.k_local, self.phase_calls_iter.get("remove", 0)
                found_o, s_o, inst_o, removed_o = self._overshoot_sweep(best)
                self.k_local, self.phase_calls_iter["remove"] = k_local0, rem_iter0
                if found_o:
                    best = s_o
                    actual = s_o
                    result = inst_o
                    self._trace_best(best)
                    self._note_success("remove", len(removed_o))
                    n = min(self.max_runtime, self.runtime_factor * len(actual))
                    self.logger.info("============> (-o) Found solution with size: " + str(len(actual)) + ", calls: " + str(self.k))
                    continue
            if self.block_removal and self.block_shrink_on_fail:
                self.block_size = max(1, self.block_size // 2)
            if self.stuck_swap_add and self.phase_budget is not None:
                self._stuck_saved = dict(self.phase_budget)
                self._stuck_mode = True
                self.phase_budget = {"remove": 1.0, "swap": 0.5, "add": 0.5}
                self.k_local = 0

            # ---------------- reduce, then (=) swap and (+) add ----------------
            half = int(len(actual) / 2)
            reduce = min(half, random.randint(1, max(1, half * 4)))
            actual = self.reduce_random(best, reduce)
            found = False

            while len(best) - len(actual) > 1:
                if self._budget_exceeded():
                    break
                if self.phase_budget and self._phase_exceeded("swap") and self._phase_exceeded("add"):
                    break
                n -= 1

                self.phase = "swap"
                self.monitor.sweep_reset("remove"); self.monitor.sweep_reset("add")
                swaps = iter(()) if self.skip_swap else self.edge_swap(actual)
                for s, removed, added, sol_ctx, temp_ctx, pred_r, pred_a in swaps:
                    if self._phase_exceeded("swap"):
                        break
                    if self.cache.contains(s):
                        continue
                    self.cache.add(s)
                    found_, inst, y = self.evaluate(s)
                    # swap halves are logged apart: their credit is shared with the other half
                    self._collect("swap_remove", sol_ctx, removed, y)
                    self._collect("swap_add", temp_ctx, added, y)
                    self.selector.observe_move(self.id_to_uv(removed) + self.id_to_uv(added), y, found_)
                    self.monitor.observe("remove", pred_r, y); self.monitor.observe("add", pred_a, y)
                    if found_:
                        self.monitor.success("remove"); self.monitor.success("add")
                    self.monitor.maybe_log(self.k, len(best), self.selector)
                    if self.learning:
                        keep = found_ or random.random() < self.p_neg_keep_swap
                        if keep and removed and self.swap_record_remove:
                            self.selector.record("remove", self.id_to_uv(sol_ctx), self.id_to_uv(removed), y,
                                                 weight=1.0 if found_ else 0.5)
                        if keep and added and self.swap_record_add:
                            self.selector.record("add", self.id_to_uv(temp_ctx), self.id_to_uv(added), y,
                                                 weight=1.0 if found_ else 0.5)
                        if found_:
                            self.selector.flush()
                        self._maybe_flush()
                    if found_:
                        found = True
                        best = s
                        actual = s
                        result = inst
                        self._trace_best(best)
                        self._note_success("remove", len(removed))
                        self.phase_success["swap"] -= 1   # counted once for the swap, not twice
                        self._note_success("add", len(added))
                        n = min(self.max_runtime, self.runtime_factor * len(actual))
                        break
                if found:
                    self.logger.info("============> (=) Found solution with size: " + str(len(actual)) + ", calls: " + str(self.k))
                    break

                actual = self.reduce_random(best, len(actual))
                neg_moves, neg_logqs = [], []
                self.phase = "add"
                self.monitor.sweep_reset("add")
                for s, _, added, sol_ctx, lq, pred, rank, M in self.edge_add(actual, best):
                    if self._phase_exceeded("add"):
                        break
                    if self.cache.contains(s):
                        continue
                    self.cache.add(s)
                    found_, inst, y = self.evaluate(s)
                    self._collect("add", sol_ctx, added, y)
                    self.selector.observe_move(self.id_to_uv(added), y, found_)
                    self.monitor.observe("add", pred, y)
                    if found_:
                        self.monitor.success("add", rank, M)
                    self.monitor.maybe_log(self.k, len(best), self.selector)
                    sol_uv = self.id_to_uv(sol_ctx)
                    added_uv = self.id_to_uv(added)
                    if self.learning:
                        if found_ or len(added) == 1 or random.random() < self.p_neg_keep:
                            self.selector.record("add", sol_uv, added_uv, y)
                        if found_:
                            if neg_moves:
                                self.selector.update_listwise("add", sol_uv, added_uv, neg_moves,
                                                              neg_logq=neg_logqs, pos_logq=lq)
                            self.selector.train_step("add")
                        else:
                            self._keep_neg(neg_moves, neg_logqs, added_uv, lq)
                        self._maybe_flush()
                    if found_:
                        found = True
                        best = s
                        actual = s
                        result = inst
                        self._trace_best(best)
                        self._note_success("add", len(added))
                        n = min(self.max_runtime, self.runtime_factor * len(actual))
                        break
                if found:
                    self.logger.info("============> (+) Found solution with size: " + str(len(actual)) + ", calls: " + str(self.k))
                    break

                to_expand = int((len(best) - len(actual)) / 2) + 1
                expand = len(actual) + min(to_expand, random.randint(1, to_expand * 4))
                if expand > len(best):
                    break
                actual = self.reduce_random(best, expand)

            if found:
                continue
            if self.retry_outer and self.k <= self.max_oracle_calls:
                self.retries += 1
                self.logger.info(f"outer iteration without improvement (k={self.k}, k_local={self.k_local}), retrying (n={n})")
                continue
            break

        self.logger.info("Oracle calls: " + str(self.k))
        if self.oracle.predict(result) == self.oracle.predict(self.G):
            self.logger.info("ERROR, returning non ctf")

        self._final_size = len(best)
        self._write_trace({"status": "ok", "calls": self.k, "proposed": self._proposed, "trace": self._trace_rows})
        removed_edges = initial_solution - best
        added_edges = best - initial_solution
        self.logger.info(f"original: {len(initial_solution)}, final: {len(best)}, "
                         f"removed: {len(removed_edges)}, added: {len(added_edges)}")
        if self.collect_path and self.collect_ids:
            self.collected.append({"mode": "final", "instance": int(self.G.id), "size": len(best), "step": self.k,
                                   "initial": self.id_to_uv(sorted(initial_solution)), "final": self.id_to_uv(sorted(best))})

        if self.learning:
            # end-of-run positives, each in its correct context
            if removed_edges:
                self.selector.record("remove", self.id_to_uv(initial_solution), self.id_to_uv(removed_edges), 1.0)
            if added_edges:
                self.selector.record("add", self.id_to_uv(best - added_edges), self.id_to_uv(added_edges), 1.0)
        return result

    def _collect(self, mode: str, sol_ctx, move, y: float) -> None:
        if not self.collect_path:
            return
        ex = self.selector._make_example(mode.split("_")[-1], self.id_to_uv(sol_ctx), self.id_to_uv(move), y)
        if ex is not None:
            # evidence block from the moves evaluated before this one (the observation comes after)
            pairs = self.selector.last_example_pairs
            rec = {"mode": mode, "instance": int(self.G.id), "size": len(move),
                   "feats": ex.feats, "y": ex.y,
                   "evid": torch.as_tensor(self.selector.evidence_block(pairs)),
                   "step": self.k}
            if self.collect_ids:
                rec["ctx"] = self.id_to_uv(sorted(sol_ctx))
                rec["move"] = self.id_to_uv(sorted(move))
            self.collected.append(rec)

    def _flush_collected(self) -> None:
        """Append this instance's examples to ``collect_examples`` (one torch file per run)."""
        if not self.collect_path or not self.collected:
            return
        os.makedirs(os.path.dirname(self.collect_path) or ".", exist_ok=True)
        old = torch.load(self.collect_path, weights_only=False) if os.path.exists(self.collect_path) else []
        torch.save(old + self.collected, self.collect_path)
        self.logger.info("[collect] %d examples from instance %s (total %d)", len(self.collected), self.G.id,
                         len(old) + len(self.collected))
        self.collected = []

    def _near_sample(self, sol: list[int], size: int) -> set[int] | None:
        """Sample ``size`` edges of ``sol`` without replacement, favouring near-miss removals; None when
        there is no near-miss information for this solution yet."""
        ys = np.array([self._near.get(e, np.nan) for e in sol], dtype=float)
        if np.all(np.isnan(ys)) or size >= len(sol):
            return None
        fill = np.nanmedian(ys)
        ys = np.where(np.isnan(ys), fill, ys)
        z = (ys - ys.mean()) / (ys.std() + 1e-9)
        w = np.exp((z - z.max()) / max(1e-6, self.near_miss_temp))
        p = (1 - self.near_miss_eps) * w / w.sum() + self.near_miss_eps / len(sol)
        rng = np.random.default_rng(random.randrange(1 << 31))
        return set(int(sol[i]) for i in rng.choice(len(sol), size=size, replace=False, p=p / p.sum()))

    def _overshoot_sweep(self, best: set[int]):
        """Uniformly random removal blocks of increasing size (plain-LBS levels), first improvement.

        Returns (found, solution, instance, removed). Bounded by the global budget and by
        ``overshoot_budget_frac`` of it for this state; not by the removal share of the iteration."""
        sol = sorted(best)
        ceiling = len(sol)
        if ceiling < 3:
            return False, None, None, None
        step = int(ceiling / self.max_neigh) + 1
        trials = self.overshoot_trials
        no_progress = self.overshoot_fallback and len(best) >= self._initial_size
        if no_progress:
            trials = self.neigh_factor ** 3
        if self.overshoot_sizes == "geometric" and not no_progress:
            sizes, b = [], ceiling * self.overshoot_ratio
            while int(b) >= 2:
                if not sizes or int(b) != sizes[-1]:
                    sizes.append(int(b))
                b *= self.overshoot_ratio
        else:
            # plain-LBS levels: its first non-trivial removal level is ``step`` (size 1 is the sweep's job)
            sizes = list(range(max(2, step), ceiling, step))
        limit = min(self.max_oracle_calls, self.k + self.overshoot_budget_frac * self.max_oracle_calls)
        self.phase = "remove"
        sol_uv = self.id_to_uv(best)
        uniform = no_progress and self.overshoot_fallback_uniform
        for size in sizes:
            for _ in range(trials):
                if self.k >= limit:
                    return False, None, None, None
                removed = self._near_sample(sol, size) if self.near_miss and not uniform else None
                if removed is not None or uniform:
                    removed = removed or set(random.sample(sol, size))
                elif self.overshoot_compose == "ranked" and self.use_model:
                    order, acq_o, lq_o = self.selector.get_trial_order("remove", sol_uv, seed=random.randrange(1 << 31))
                    if self.feature_targets:
                        ids, _, _ = self._mix([self.label_to_id[e] for e in order], acq_o, lq_o, self._subs_in(best))
                        removed = set(ids[:size])
                    else:
                        removed = self.uv_to_id(order[:size])
                else:
                    removed = set(random.sample(sol, size))
                s = best.difference(removed)
                if self.cache.contains(s):
                    continue
                self.cache.add(s)
                k0 = self.k
                found_, inst, y = self.evaluate(s)
                self.overshoot_calls += self.k - k0
                self._collect("remove", best, removed, y)
                self.selector.observe_move(self.id_to_uv(removed), y, found_)
                if found_:
                    self.overshoot_succ.append(size)
                    if self.learning:
                        self.selector.record("remove", sol_uv, self.id_to_uv(removed), y,
                                             weight=self.block_example_weight)
                    return True, s, inst, removed
        return False, None, None, None

    def _keep_neg(self, neg_moves: list, neg_logqs: list, move_uv, lq) -> None:
        """Keep the first negatives, then reservoir-sample the rest (cap max_listwise_negs)."""
        if not move_uv:
            return      # a substitution-only move: nothing the selector scores
        if len(neg_moves) < self.max_listwise_negs:
            neg_moves.append(move_uv)
            neg_logqs.append(lq)
            return
        j = random.randrange(len(neg_moves) + 1)
        if j < self.max_listwise_negs:
            neg_moves[j] = move_uv
            neg_logqs[j] = lq

    # ---------------------------------------------------------------- evaluate

    def evaluate(self, solution: set[int]) -> tuple[bool, GraphInstance | None, float]:
        """Returns (flipped, instance, y_soft). y_soft is 1.0 on a flip and the probability mass on
        the counterfactual class otherwise (0/1 when the oracle exposes no probabilities)."""
        new_data = np.copy(self.G.data)
        self.disturb(new_data, self.G.directed, solution)
        y_best = 0.0
        if self.attributed:
            if self.method_success is None:
                self.method_success = [0] * len(self.methods)
            order = range(len(self.methods))
            if self.method_policy == 'thompson':
                if self.method_beta is None:
                    self.method_beta = [[0, 0] for _ in self.methods]
                draws = [random.betavariate(1 + a, 1 + b) for a, b in self.method_beta]
                order = sorted(order, key=lambda i: -draws[i])[:self.method_max]
            elif self.adaptive_method_order:
                order = sorted(order, key=lambda i: -self.method_success[i])
            for mi in order:
                method = self.methods[mi]
                self.k += 1
                self.k_local += 1
                self.phase_calls[self.phase] += 1
                self.phase_calls_iter[self.phase] += 1
                node_features = method(new_data, self.G.node_features)
                new_g = GraphInstance(id=self.G.id, label=0, data=new_data,
                                      directed=self.G.directed, node_features=node_features)
                flipped, p_cf = self.M.classify(new_g)
                y_best = max(y_best, p_cf)
                if self.method_beta is not None:
                    self.method_beta[mi][0 if flipped else 1] += 1
                if flipped:
                    self.method_success[mi] += 1
                    return True, new_g, 1.0
        else:
            self.k += 1
            self.k_local += 1
            self.phase_calls[self.phase] += 1
            self.phase_calls_iter[self.phase] += 1
            new_g = GraphInstance(id=self.G.id, label=0, data=new_data,
                                  directed=self.G.directed, node_features=self._features_for(solution))
            if self.recompute_features:
                self.dataset.manipulate(new_g)
            flipped, p_cf = self.M.classify(new_g)
            y_best = max(y_best, p_cf)
            if flipped:
                return True, new_g, 1.0
        return False, None, y_best

    def _features_for(self, solution):
        """The input's node features with the substitutions of ``solution`` applied."""
        subs = [i for i in solution if i >= self.EPlus] if self.feature_targets else []
        if not subs:
            return self.G.node_features
        features = np.array(self.G.node_features, copy=True)
        for i in subs:
            node, value = self.feature_targets[i]
            features[node] = value
        return features

    def disturb(self, data, directed, solution: set[int]):
        for i in solution:
            if i >= self.EPlus:
                continue                # a node-feature substitution, applied by evaluate
            (n1, n2) = self.labels[i]
            data[n1, n2] = (data[n1, n2] + 1) % 2
            if not directed:
                data[n2, n1] = (data[n2, n1] + 1) % 2

    # ----------------------------------------------------------- neighbourhoods

    def _trial_schedule(self, mode: str, levels: list[int]) -> list[int]:
        """Trials per level. Budget-neutral reallocation towards the level closest to the EMA of
        successful move sizes when ``adaptive_trials`` is on (Sonnerat et al. 2021 style)."""
        base = self.neigh_factor * 3
        if not self.adaptive_trials or len(levels) < 3:
            if mode == "remove" and self.block_removal:
                out = [2 * base if lv <= 2 else base for lv in levels]
                if self.block_policy == "bandit" and self.bandit_block_trials > 0:
                    out = [self.bandit_block_trials if lv > 1 else t for lv, t in zip(levels, out)]
                return out
            return [base] * len(levels)
        target = self.size_ema[mode]
        j_star = min(range(len(levels)), key=lambda j: abs(levels[j] - target))
        far = max(1, len(levels) // 2)
        sched = []
        for j in range(len(levels)):
            if j == j_star:
                sched.append(2 * base)
            elif abs(j - j_star) >= far:
                sched.append(max(1, base // 2))
            else:
                sched.append(base)
            if mode == "remove" and self.block_removal:
                # block rungs keep the full trial count; single/pair rungs keep the v2 count
                sched[-1] = max(sched[-1], 2 * base if levels[j] <= 2 else base)
                if self.block_policy == "bandit" and self.bandit_block_trials > 0 and levels[j] > 1:
                    sched[-1] = self.bandit_block_trials
        return sched

    def _bandit_ladder(self, ceiling: int) -> list[int]:
        """Rung sizes ordered by Thompson-sampled value size * P(success); rung 1 always present."""
        sizes = [1]
        k = 2
        while k <= min(64, ceiling - 1):
            sizes.append(k)
            k *= 2
        scored = []
        for sz in sizes:
            if sz == 1:
                continue
            su, tr = self.rung_stats.get(sz, [0, 0])
            # prior Beta(1, sz): larger blocks must earn their trials; never permanently excluded
            p_hat = random.betavariate(su + 1, tr - su + sz)
            scored.append((sz * p_hat, sz))
        scored.sort(reverse=True)
        blocks = [sz for v, sz in scored[: max(0, self.bandit_max_rungs - 1)] if v > self.bandit_min_value]
        return sorted(blocks, reverse=True) + [1]

    def _unlock_ladder(self, ceiling: int) -> list[int]:
        """Descending rungs [largest eligible, ..., 1]. Size 2k is eligible only when size k has been
        tried at least ``unlock_min_trials`` times with success rate >= ``unlock_rate``; an eligible size
        whose own rate dropped below unlock_rate/2 is skipped. Rung 1 is always tried last."""
        rungs = [1]
        k = 1
        while 2 * k <= min(64, ceiling - 1):
            su, tr = self.rung_stats.get(k, [0, 0])
            if tr < self.unlock_min_trials or su / float(tr) < self.unlock_rate:
                break
            k *= 2
            su2, tr2 = self.rung_stats.get(k, [0, 0])
            if tr2 >= self.unlock_min_trials and su2 / float(tr2) < self.unlock_rate / 2.0:
                continue
            rungs.append(k)
        return sorted(rungs, reverse=True)

    def _block_ladder(self, ceiling: int, step: int) -> list[int]:
        """Level order for ranked block removal: start at the adaptive block size, halve down to 1
        (the v2 behaviour is the tail of this ladder), then the usual ascending levels above it."""
        k = max(1, min(int(self.block_size), ceiling - 1))
        ladder = []
        while k >= 1:
            ladder.append(k)
            if k == 1:
                break
            k //= 2
        # Descending rungs only. The block size doubles after each success, so larger blocks are
        # reached through successes, not by sweeping every level: a sweep where even single removals
        # fail must stay cheap (in attributed mode each trial costs several oracle calls) so that the
        # swap and add phases still get their share of the per-iteration budget.
        return ladder

    @staticmethod
    def _window(order, k: int, t: int):
        m = len(order)
        if k >= m:
            return list(order)
        start = (t * k) % m
        end = start + k
        if end <= m:
            return order[start:end]
        return order[start:] + order[: end - m]

    def reduce_random(self, solution: set[int], i: int) -> set[int]:
        if len(solution) < i:
            raise ValueError("The set does not have enough elements.")
        if self.feature_targets:
            removed, _ = self._propose_ids("remove", solution, i)
            return solution.difference(removed)
        removed = self.selector.propose_removals(self.id_to_uv(solution), i)
        return solution.difference(self.uv_to_id(removed))

    def edge_remove(self, solution: set[int]):
        uv_solution = self.id_to_uv(solution)
        ceiling = len(solution) if self.feature_targets else len(uv_solution)
        if ceiling == 0:
            return
        order, acq, logq = self.selector.get_trial_order("remove", uv_solution, seed=random.randrange(1 << 31), sweep=True)
        if self.feature_targets:
            order, acq, logq = self._mix([self.label_to_id[e] for e in order], acq, logq, self._subs_in(solution))
        m = len(order)
        if m == 0:
            return
        step = int((ceiling / self.max_neigh) + 1)
        levels = list(range(1, ceiling, step))
        if self.block_removal:
            if self.block_policy == "bandit":
                levels = self._bandit_ladder(ceiling)
            elif self.block_policy == "unlock":
                levels = self._unlock_ladder(ceiling)
            else:
                levels = self._block_ladder(ceiling, step)
        for i, trials in zip(levels, self._trial_schedule("remove", levels)):
            k = min(i, m)
            if self.fill_remove_share and i == 1 and self.phase_budget:
                trials = max(trials, m)      # bounded by the phase share check in the caller
            for t in range(trials):
                if self.block_random_mix and (t % 2 == 1) and k < m:
                    idx = sorted(random.sample(range(m), k))
                else:
                    idx = self._window(list(range(m)), k, t // 2 if self.block_random_mix else t)
                removed = [order[j] for j in idx]
                lq = float(np.mean(logq[idx])) if len(idx) else 0.0
                pred = float(np.mean(acq[idx])) if len(idx) else 0.0
                rank = int((acq > pred).sum())
                if self.feature_targets:
                    removed_set = set(removed)
                    removed = self.id_to_uv(removed)
                else:
                    removed_set = self.uv_to_id(removed)
                self.selector.note_tried("remove", uv_solution, removed)
                yield [solution.difference(removed_set), removed_set, [], solution, lq, pred, rank, m]

    def edge_add(self, solution: set[int], best):
        uv_solution = self.id_to_uv(solution)
        ceiling = (len(best) - len(solution)) + 1
        step = int(ceiling / self.max_neigh) + 1
        order, acq, logq = self.selector.get_trial_order("add", uv_solution, seed=random.randrange(1 << 31), sweep=True)
        if self.feature_targets:
            order, acq, logq = self._mix([self.label_to_id[e] for e in order], acq, logq,
                                         sorted(set(self.feature_targets) - set(solution)))
        m = len(order)
        if m == 0:
            return
        levels = list(range(1, ceiling, step))
        for i, trials in zip(levels, self._trial_schedule("add", levels)):
            k = min(i, m)
            for t in range(trials):
                idx = self._window(list(range(m)), k, t)
                added = [order[j] for j in idx]
                lq = float(np.mean(logq[idx])) if len(idx) else 0.0
                pred = float(np.mean(acq[idx])) if len(idx) else 0.0
                rank = int((acq > pred).sum())
                if self.feature_targets:
                    added_set = set(added)
                    added = self.id_to_uv(added)
                else:
                    added_set = self.uv_to_id(added)
                self.selector.note_tried("add", uv_solution, added)
                yield [solution.union(added_set), [], added_set, solution, lq, pred, rank, m]

    def edge_swap(self, solution: set[int]):
        ceiling = min(len(solution), (self.EPlus - len(solution))) + 1
        step = int(ceiling / self.max_neigh) + 1
        for i in range(1, ceiling, step):
            for _ in range(self.neigh_factor * 3):
                near = self._near_sample(sorted(solution), i) if self.near_miss else None
                if self.feature_targets:
                    if near is not None:
                        removed_set, pred_r = set(near), 0.0
                    else:
                        removed_set, pred_r = self._propose_ids("remove", solution, i)
                    temp_solution = solution.difference(removed_set)
                    added_set, pred_a = self._propose_ids("add", temp_solution, i)
                    yield [temp_solution.union(added_set), removed_set, added_set, solution, temp_solution, pred_r, pred_a]
                    continue
                if near is not None:
                    removed, pred_r = self.id_to_uv(near), 0.0
                else:
                    removed, pred_r = self.selector.propose_scored("remove", self.id_to_uv(solution), i)
                removed_set = self.uv_to_id(removed)
                temp_solution = solution.difference(removed_set)
                added, pred_a = self.selector.propose_scored("add", self.id_to_uv(temp_solution), i)
                added_set = self.uv_to_id(added)
                yield [temp_solution.union(added_set), removed_set, added_set, solution, temp_solution, pred_r, pred_a]

    # ------------------------------------------------------------------ helpers

    def id_to_uv(self, ids) -> list[tuple[int, int]]:
        # substitution ids (>= EPlus) are not pairs: the selector only ever sees edge edits
        return [self.labels[i] for i in ids if i < self.EPlus]

    def _subs_in(self, solution) -> list[int]:
        return sorted(i for i in solution if i >= self.EPlus)

    def _mix(self, order_ids: list[int], acq, logq, extra):
        """Insert the substitution ids ``extra`` at uniformly random positions of a ranked edge order. They
        take the order's mean acquisition and log-probability (the selector scores edges only)."""
        acq = np.asarray(acq, dtype=np.float32)
        logq = np.asarray(logq, dtype=np.float32)
        if not extra:
            return list(order_ids), acq, logq
        n = len(order_ids) + len(extra)
        pos = set(random.sample(range(n), len(extra)))
        extra = random.sample(sorted(extra), len(extra))
        a0 = float(acq.mean()) if len(acq) else 0.0
        l0 = float(logq.mean()) if len(logq) else 0.0
        ids, A, L = [], [], []
        jo = je = 0
        for p in range(n):
            if p in pos:
                ids.append(extra[je]); A.append(a0); L.append(l0); je += 1
            else:
                ids.append(order_ids[jo]); A.append(acq[jo]); L.append(logq[jo]); jo += 1
        return ids, np.asarray(A, dtype=np.float32), np.asarray(L, dtype=np.float32)

    def _propose_ids(self, mode: str, solution: set[int], X: int):
        """X edits to remove from (or add to) ``solution``, uniformly split between edges and substitutions
        by their share of the joint pool; the edges come from the selector. Returns (ids, prediction)."""
        n_edges = sum(1 for i in solution if i < self.EPlus)
        if mode == "remove":
            f_pool, e_pool = self._subs_in(solution), n_edges
        else:
            f_pool, e_pool = sorted(set(self.feature_targets) - set(solution)), self.EPlus - n_edges
        n_f = 0
        if f_pool and X > 0:
            tot = e_pool + len(f_pool)
            n_f = sum(1 for j in random.sample(range(tot), min(X, tot)) if j < len(f_pool))
        uv, pred = self.selector.propose_scored(mode, self.id_to_uv(solution), X - n_f)
        if self.trace and mode in self._proposed:
            self._proposed[mode][0] += len(uv)
            self._proposed[mode][1] += n_f
        return self.uv_to_id(uv) | set(random.sample(f_pool, n_f)), pred

    def _trace_best(self, best) -> None:
        """[oracle calls so far, edge edits, substitutions, feature cost] of the best solution."""
        if not self.trace:
            return
        subs = [i for i in best if i >= self.EPlus]
        self._trace_rows.append([int(self.k), len(best) - len(subs), len(subs),
                                 round(sum(getattr(self, "sub_cost", {}).get(i, 0.0) for i in subs), 4)])

    def _write_trace(self, row: dict) -> None:
        if not self.trace:
            return
        fold = self.local_config['parameters'].get('fold_id', -1)
        os.makedirs(self.monitor_dir, exist_ok=True)
        path = os.path.join(self.monitor_dir, f"trace_{self.model_tag}_{self.dataset.name}_f{fold}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps({"fold": fold, "instance_id": int(getattr(self.G, 'id', -1)), **row}) + "\n")

    def uv_to_id(self, uv) -> set[int]:
        return {self.label_to_id[(i, j) if i < j else (j, i)] for (i, j) in uv if i != j}

    def write(self):
        pass

    def read(self):
        pass
