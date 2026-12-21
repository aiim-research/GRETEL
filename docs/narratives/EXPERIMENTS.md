# Narrative probes paper: experiment plan

Plan of every run needed for the paper "What Changed and Why: Probing Graph Counterfactual Narratives and Their Narrators", written on 1 November 2026. It is the source for building the experimental setup on `dev-narrative`. Configs do not need to exist yet: this file says what has to be run, and section 3 says what code is missing to run it.

The paper drafts live in the phd project (`2-2026-09-What Changed and Why - .../article-es/` and `.../article/`). Their experimental section is written as one `\TODO` per experiment, and the research questions below (RQ1 to RQ9) are the ones in those drafts. This file supersedes the September `PLAN-EXPERIMENTOS.md` of the phd project for anything about runs.

## 0. Starting point

**Branch.** `dev-narrative` starts from `origin/main` at `ca7149b27` (the merge of #87, the BLS fixes). The intended order is:

1. Merge Gianrico's PRs into this branch: #88 (typed edit set and reconstruction metrics), #89 (seeded Tree-Cycles and molecule generators), #90 (AIDS class names) and then #91 (graph probes, which contains #88 and #89 underneath).
2. Cherry-pick from `dev-bls-selector` whatever the minimality arm needs. Candidates to check: the Tree-Cycles generator fixes (`0f3bb6a97`) and any BLS change not already in #87.
3. Build the missing code of section 3 on top.

**What #91 already provides**, so it does not have to be written again:

| Piece | Where (in #91) |
|---|---|
| Typed edit set as ground truth, strict precision, recall, F1 and Jaccard per edit type | `src/utils/typed_delta.py`, `src/utils/reconstruction_metrics.py` |
| Two passes: generation (`ProbeNarratives`, `ProbeDump`) and offline judges (`scripts/run_paper_probes.py`) | `src/evaluation/future/stages/probe_*.py` |
| Two-part generator answer (`edits` plus `Natural_Language_Explanation`), strict parsing, error statuses | `docs/paper-probes.md` |
| Judge configured apart from the generator, with a family check | `probe_stage.py`, offline configs |
| Reconstruction with `context` on/off and `mode` dict/full | `src/utils/reconstruction_probe.py` |
| Recourse with the no-explanation control, reuse rejection, `target` and `flip` success | `src/utils/recourse_probe.py` |
| Reversal (structural plus Alejandra's YES/NO) | `src/utils/reversal_probe.py`, to be replaced, see C1 |
| HuggingFace backend (transformers or vLLM) and OpenRouter backend (untested) | `src/LLMexplaneability/huggingface.py`, `openrouter.py` |
| `OracleView` (drops bond features and SMILES) and `FeatureNames` (AIDS atom names) | `src/dataset/manipulators/` |
| Padding hidden from prompts (BBBP DCE config) | `lab/config/probes/paper_bbbp_dce_*.jsonc` |
| Model matrix runner and Slurm script | `scripts/paper_probe_matrix.py`, `scripts/slurm_paper_probes.sh` |

## 1. Design the runs follow

These come from the paper drafts and are fixed unless stated in section 2.

- **Three probes.** Reconstruction measures R1 (the edit set can be recovered from the narrative). Recourse measures R2 (the stated mechanism suffices to flip the oracle along another path), with its no-explanation control. Consistency measures C, a property of the **narrator** (the LLM that writes the narrative), not of a single narrative.
- **Consistency** has three tests, each scored only by an external judge with a **compatibility** criterion (both mechanisms could be true of the same change). A narrative with no mechanism fails.
  - Inversion: narrate G' to G. The mechanism must be compatible with the negation of the original.
  - Renaming: permute the node indices of G and G' and narrate again. The mechanism must be compatible with the original, with the names changed.
  - Identity: narrate the same input again with another sampling seed. The mechanism must be compatible with the original. This is the noise floor: inversion and renaming are reported as a drop with respect to it.
- **No structural scoring for Consistency.** It was almost redundant with Reconstruction and did not measure the mechanism.
- **Graph level only.** Tree-Cycles, BBBP and AIDS. No node-level datasets.
- **Minimality factor.** Every instance is narrated from its DCE seed and from its LBS-minimized version (not necessarily a subset of the seed). A third arm, a random subset of the seed of the minimized size, controls for size and is scored with Reconstruction only.
- **Surface metrics** (distinct-n, MTLD, Self-BLEU) are a negative control, not quality measures.
- **The reader** is an expert in the domain of the data. Nodes are serialized with named attributes, without padding nodes, 2D coordinates or bond types.
- **Out of scope for this paper:** node-level runs, the structural Reversal score, minimization as a consistency test (by the reachability proposition of the LBS paper the minimized counterfactual can flip the model for another reason), the veracity control (phd line B4), background perturbation as a consistency test, and the sampling estimator of sufficiency (phd line B3).

## 2. Decisions to take before writing configs

| # | Decision | Status and recommendation |
|---|---|---|
| D1 | Datasets | Tree-Cycles, BBBP and AIDS, agreed with Gianrico. |
| D2 | Tree-Cycles size | With 28 nodes all probes saturate (Gianrico's pilot). Use a harder variant (more nodes and cycles, e.g. the existing 64-node setting) or keep Tree-Cycles only as a validation with a known mechanism. |
| D3 | Padding | Either retrain the oracles without padding or keep the current oracles and only hide padding from the prompts (already done in #91 for BBBP DCE). The second option keeps the LBS paper's setup. |
| D4 | Seed generator | DCE. Its seeds are real molecules and LBS minimizes them. OFS can produce chemically invalid structures. |
| D5 | Primary Reconstruction condition | Pending. The paper's inherited text says narrative only and no context, but the expert reader has the instance at hand, which is closer to CTX-on. |
| D6 | Feature matching | `identity` or `transition`, and whether a judge answer missing a from/to value drops the whole instance (`judge_unparsed`). Open protocol question of #91, matters for BBBP and AIDS. |
| D7 | Soft matching | Whether it is still needed with named features (the judge outputs column names). If kept: lemmatization plus embedding similarity with threshold tau for attribute values, exact matching for node indices. |
| D8 | Narrators | The paper lists Qwen2.5-Instruct 3B, 7B, 14B and 32B, Llama-3.1-8B-Instruct and Gemini 2.5 Flash. #91 pilots with Qwen3-8B. Fix the list and the exact revisions. |
| D9 | Judges | DeepSeek-V3.2 (primary), GPT-OSS-120B and Gemini 3 Flash (robustness), never on narratives of their own family. Access through OpenRouter needs a live smoke test. |
| D10 | Sampling | Temperature T > 0 (the identity test needs non-deterministic sampling), top-p, max tokens and seeds, the same for generation and identity. |
| D11 | Sizes | N instances per dataset (the paper says 100), the default Recourse budget K and the values of the budget sweep. |

## 3. Code to write on top of #91

| # | What | Notes |
|---|---|---|
| C1 | **Consistency probe** replacing Reversal in the paper path | One judge verdict per test (inversion, renaming, identity). New judge prompt with the compatibility criterion: compatible with the negation for inversion, with the original for renaming and identity, negative when no mechanism is stated. The current YES/NO prompt checks same entities, inverted edits and swapped classes, which is mostly structural. |
| C2 | **Renaming transformation** in `ProbeNarratives` | Draw a node permutation pi per instance (seeded, saved), apply it to G and G' (features, adjacency, edit set), narrate the permuted pair, and keep pi so the judge can compare mechanisms with the names mapped back. |
| C3 | **Identity transformation** in `ProbeNarratives` | A second direct generation with another sampling seed, same prompt. Requires per-call seed control in the backends (C10). |
| C4 | Drop the structural Reversal score from the paper path | Keep the code if useful elsewhere, but no paper table uses it. |
| C5 | **Minimality arms paired by instance** | Seed arm (`Dummy` minimizer, as in `lab/config/llm_exp_generate_minimize/*/dce/dce-dummy`) and minimized arm (`LocalSearch`) on the same instances and oracle, with a pairing key in the dumps. |
| C6 | **Random-subset control arm** | For each instance, draw a random subset of the seed's edits with the size of the minimized edit set (seeded, saved), build G plus that subset, narrate it and score it with Reconstruction only. It is not a valid counterfactual, so Recourse and the flip check do not apply. |
| C7 | **Recourse budget K** | K as an explicit prompt parameter (the old prompt has a `K={{K}}` placeholder) and enforced on the proposal, the same K in both arms, plus a runner for the sweep. |
| C8 | **Soft matcher**, if D7 keeps it | Run offline over saved extractions, reported next to the strict score. |
| C9 | **Surface metrics** offline | `DistinctN`, `MTLD` and `SelfBLEU` already exist in `src/LLMexplaneability/explanation_evaluator.py`. Run them over the narrative field of every saved answer. |
| C10 | **Backends** | Per-call temperature, top-p, max tokens and seed for every backend, saved in the dumps. A Gemini backend in the new interface, or Gemini through OpenRouter. Live smoke test of OpenRouter with the three judges. |
| C11 | **Self-evaluation mode** | An explicit flag that lets the narrator judge its own inversion test, only for E6. The family check must stay on everywhere else. |
| C12 | **Analysis scripts** | See section 6. |

## 4. Experiments

Every experiment reads the same generated pairs, and nothing is generated twice. "Pair" means one instance, one arm and one narrator.

| Id | What | Datasets and arms | Who | Feeds |
|---|---|---|---|---|
| **E0** | Pilot after C1 to C3, C10: one dataset, a few instances, one narrator, primary judge, every probe. Checks parse rates, statuses and cost per pair before the full matrix. Includes the Tree-Cycles size choice (D2). | Tree-Cycles (chosen variant), then BBBP | 1 narrator, primary judge | sanity |
| **E1** | **Generation pass.** Direct, inverse, renamed and identity narratives for every pair, with the two-part answer. | 3 datasets x 2 arms (seed, minimized) x N instances | all narrators | everything |
| **E2** | **Primary judge pass** over E1: Reconstruction under the four conditions (CTX on/off x MODE dict/full), Recourse with and without explanation at the default K, the three Consistency verdicts. | all of E1 | primary judge | RQ1 to RQ7 |
| **E3** | **Minimality control arm.** Narrate the random-subset pair and score it with Reconstruction. | 3 datasets x random-subset arm x N | all narrators, primary judge | RQ5 |
| **E4** | **Recourse budget sweep.** With and without explanation for every K in the sweep. | a subset, e.g. Tree-Cycles and BBBP, minimized arm | primary judge as the acting model | RQ9 |
| **E5** | **Judge robustness.** Rerun the judges over E1 without regenerating (`rerun-judges`): Reconstruction (the four conditions on the RQ7 subset, CTX-off/MODE-dict everywhere), Recourse proposals and Consistency verdicts. | all, or a stated subset | GPT-OSS-120B, Gemini 3 Flash | robustness block, RQ7 |
| **E6** | **Self-evaluation.** Each narrator judges its own inversion test, compared with the external primary judge. Repeats Alejandra's preliminary result (Llama-70B and Qwen-72B at 1.0 with self-judging, 0.83 and 0.88 with Gemini) under the compatibility criterion. | Tree-Cycles, optionally BBBP | narrators as judges (C11) | robustness block |
| **E7** | **Surface metrics** over every narrative of E1 and their correlation with the three probes. | offline | none | surface-control block |
| **E8** | **Strict versus soft matching** over the saved extractions of E2 and E5. | offline | none | RQ8 |

## 5. Calls per pair

With the primary judge: 4 generations (direct, inverse, renamed, identity), 4 Reconstruction extractions (CTX x MODE), 3 Consistency verdicts and 2 Recourse proposals, i.e. **13 calls per pair**. On top of that:

| Extra | Calls |
|---|---|
| E3, random-subset arm | 1 generation plus the Reconstruction extractions per instance and narrator |
| E4, budget sweep | 2 per value of K per pair of the subset |
| E5, each robustness judge | 9 per pair (4 extractions, 3 verdicts, 2 proposals), fewer if Reconstruction runs only CTX-off/MODE-dict |
| E6, self-evaluation | 1 per pair of the subset |

Example: 3 datasets x 100 instances x 2 arms x 6 narrators = 3,600 pairs, so about 47,000 primary-judge calls, plus up to about 65,000 for the two robustness judges if they cover everything. Restricting E5 to a subset is the main lever on cost.

## 6. Analyses (one script each, over the saved records)

| Analysis | RQ |
|---|---|
| Reconstruction gap MODE-full minus MODE-dict on the intersection of samples across conditions, per dataset and narrator, under strict and soft matching | RQ1 |
| Recourse flip rate with and without explanation, lift, rejected proposals (`reused_original`, invalid), and on Tree-Cycles the fraction of flipping proposals that break or create a cycle (the known mechanism) | RQ2 |
| Consistency per test and narrator, drops of inversion and renaming with respect to identity, fraction of instances passing all three | RQ3 |
| Pairwise correlation between the three probes, Reconstruction against Recourse quadrants, systematic failures per narrator, agreement between the two identity samples | RQ4 |
| Seed versus minimized on the three probes, paired by instance, and the random-subset arm on Reconstruction | RQ5 |
| Edit family (edges versus atom attributes on BBBP and AIDS), best-of over conditions (ceiling), narrator scale, dataset | RQ6 |
| The CTX x MODE matrix under the three judges | RQ7 |
| Strict versus soft matching per edit family | RQ8 |
| Recourse lift as a function of K | RQ9 |
| Judge agreement: correlation and MAE of Reconstruction F1, change of Recourse lift by acting model, kappa of Consistency verdicts, and self-evaluation versus external judge | robustness block |
| Correlation of the surface metrics with each probe | surface-control block |
| Parse rates and status counts per narrator, as a first-class result | setup and appendix |

Comparisons across conditions always use the intersection of samples valid in every condition, and every table reports N per cell.

## 7. Suggested order

1. Take the decisions D2 to D11 that block configs (at least D2, D3, D6, D8, D9, D10).
2. Merge #88 to #91 and the cherry-picks, then write C1 to C3, C5 and C10.
3. E0 on the chosen Tree-Cycles variant, then on BBBP.
4. C6, C7, C9, C11 and C12, then E1 and E2 for one narrator end to end.
5. The full E1 and E2, then E3 to E6.
6. E7 and E8 offline, and the analyses of section 6.

## 8. Status on 3 November 2026

Step 2 of section 0 is done: Gianrico's #88 and #91 are merged into this branch, #90 went to `main` (#92 brought the general framework fixes of `dev-bls-selector` there too), and #89 was closed because `main` fixed `TreeCyclesRand` and `MolGenerator` in place; the probe configs use them.

Decisions taken:

| # | Decision |
|---|---|
| D2 | Tree-Cycles with 500 graphs of 64 nodes, 40 % of the nodes in cycles, rule oracle. |
| D3 | The current oracles, padding hidden from the prompts (BBBP and AIDS as in Gianrico's DCE pilots). |
| D4 | DCE seeds, LBS with the LBS paper's parameters. |
| D8 | Qwen2.5-Instruct 3B, 7B, 14B and 32B and Llama-3.1-8B-Instruct in bf16. Gemini 2.5 Flash waits for API access. |
| D9 | Until there is API access, GPT-OSS-120B (local) is the only judge and plays the primary role; DeepSeek-V3.2 and Gemini 3 Flash, and with them E5, wait. |
| D10 | Temperature 0.7, top-p 0.95, 1024 output tokens, seed 0; the identity narrative uses seed 1. |
| D11 | 100 instances per dataset (fold 0 of 5 splits for Tree-Cycles, of 20 for BBBP and AIDS); Recourse K = the instance's minimized edit count, the same for both arms and for the seed and minimized pairs of an instance; sweep K in 1, 2, 3, 5, 8. |

Still open: D5 (all four CTX x MODE conditions are run, so it only changes which one the tables lead with), D6 (runs use `transition`, as the pilots), D7 (C8 not written). Also open: the Tree-Cycles domain text (`dataset_infos/tcr.json`) states the classification mechanism to the narrator, which may explain part of the saturation of the pilots.

Code: C1 (`src/utils/consistency_probe.py`), C2 and C3 (`directions` of `ProbeNarratives`), C4 (Reversal stays in the code, no paper config uses it), C5 and C6 (`arms`), C7 (`budget` of the Recourse conditions), C10 for the HuggingFace backend (per-prompt seeds, sampling saved per answer) and C11 (`self_evaluation`) are written and tested (`tests/narrative_arms_unit.py`). Not written: C8, C9 runs and C12 (offline, after the runs), and API backends with per-call seeds (OpenRouter refuses per-prompt seeds for now). The runs, their batches and the server steps are in `RUNS.md`.

## 9. Update of 4 November 2026: protocol v2

The padding turned out to be a framework-wide problem (task 0 of the research plan, `docs/v2/README.md`): the GCN oracles read the amount of padding, and the minimizers edited padding rows (a quarter of the BBBP minimized arm in the first smoke). The pairs pass now runs on protocol v2, which replaces D3:

- **No padding.** Every graph at its own size, the oracles retrained without padding (and with the GCN layers their configs ask for). OracleView and FeatureNames stay. Nothing is hidden from the prompts any more.
- **Isolated nodes deleted.** A node an edit leaves without edges is deleted; salt ions are removed at load. Deleted atoms are reported as `nodes_removed` and left out of the counterfactual's text.
- **Seed arm.** DCE's nearest molecule of the other class, matched atom to atom by assignment and written as edits on the input (bond edits, atom substitutions, deleted atoms). It is always a counterfactual. With the assignment, the seed is far more readable than in v1 (BBBP: about 18 bond edits and 45 feature changes, against about 115 index-matched edits).
- **Minimized arm.** BLS-F, the bounded local search over bond edits and atom substitutions towards the seed (`local_search_features`), not the first paper's edge-only BLS: with seeds that change atoms, the edge-only BLS often cannot improve and returns the seed, which would erase the minimality contrast. The paper should name it as the LBS variant with feature substitutions. BBBP: about 2.3 bond edits and 7.5 atom substitutions.
- **Smokes.** BBBP 100 of 100 and AIDS 98 of 98 instances with the three arms valid, Tree-Cycles 64 all valid, and an E0 matrix prepares from these pairs. The configs and the tutorial (`RUNS.md`) are updated; the scopes are `narr-<dataset>_dce_lclsf`.
- **Judges and prompts (4 November).** Until there is API access every judge is local: GPT-OSS-120B is the primary judge of the three probes and of the Recourse sweep, and GLM-4.7-Flash (another family, already used as a judge in Gianrico's pilots) is a local robustness judge on Reconstruction CTX-off/MODE-dict, Consistency and Recourse, a first part of E5. The Recourse prompt (Alejandra's FlipRateEvaluator task) no longer carries the unfilled `K={{K}}` placeholder: the goal states the budget K, and the original counterfactual is named as the judge sees it (ORIGINAL EDITS). The matrix runs on any `fast` GPU of the `cuda` partition, the jobs of one role side by side.
- **Prompts (4 November, protocol 9).** Gianrico's prompts (the Reconstruction extractor, the two-part output schema, the graph text) are unchanged. The narrator's rules (the explanation pipeline's) ask for the root causes the modifications support, at most five, instead of "the top 3-5": three causes for a one-edit counterfactual invite invented ones and would bias the minimality factor. The Consistency judge prompt (new) was refined and checked for format with a small model. Open: the narrator prompts are long (median 8 to 9 thousand tokens; 4 % of BBBP and 11 % of AIDS above 16 384, a few up to 35 000), mostly redundant edge lists on Tree-Cycles and raw 23- to 42-column feature vectors on the molecules.
- **Runs (5 November).** Two accounts in parallel (Rodrigo: Qwen2.5-32B and Llama-3.1-8B; Gianrico: Qwen2.5-3B, 7B and 14B), same pairs, judges, revisions and vLLM version; one run per dataset and account, one batch per dataset (`paper_probe_matrix.py fleet`, throttled Slurm arrays), each launched when the previous one is over: Tree-Cycles, BBBP, AIDS. The separate E0 pilot is dropped: Tree-Cycles, which ends first, plays its role. The judge validation V0 (annotated and synthetic narratives, three candidate judges) is prepared by Rodrigo and Gianrico together after the batches; if it disqualifies the primary judge on a probe, only the judges are rerun. Tutorials: `RUNS.md`, `RUNS_RODRIGO.md`, `RUNS_GIANRICO.md`.
- **Plan B (6 November).** Our home quotas (64 GB) cannot hold the weights (the two judges alone take 65 and 62 GB, and the GPU nodes' local disks have 27 to 57 GB free), while Gianrico's account has 512 GB with his pilot models already downloaded. Every GPU run moves to his account, with one batch per dataset. The narrators become the models of his pilots, at his revisions: Qwen3.5 2B, 4B, 9B and 27B (the scale ladder) and Gemma-4-31B-it (another family), replacing Qwen2.5 3B to 32B and Llama-3.1-8B (D8: the draft's list has to change). The judges stay: GPT-OSS-120B (primary, the only new download, 65 GB), GLM-4.7-Flash (robustness), GPT-OSS-20B (V0). Context 40 960 tokens: 9 of the 2 718 narrator prompts of the pairs exceed 32 768. Pairs, computed on the server on 5 November and in `dev`: Tree-Cycles 64 100 instances, BBBP 102, AIDS 100, every arm valid; BBBP and AIDS are identical to the local smoke runs of the same instances (graphs, truth and user prompts), and one Tree-Cycles instance differs only in the minimized edge, because BLS-F seeds its random generator once per run and the smoke ran another subset of instances.

## 10. Update of 16 November 2026: plan C, everything local on shared GPUs

**What happened.** From 9 to 15 November no model ran. Gianrico's batches (with GPT-OSS-20B in place of 120B as a first probe) waited first for 70 GB and then for 90 GiB of free memory on an H200 that had about 54 GB free. The H200s are shared: Slurm gives a job the card, not its memory, and other users' jobs hold most of it.

**Diagnosis.** One memory threshold for every model. vLLM takes a fraction of the whole card (`gpu_memory_utilization`) and refuses to start when that fraction is not free (checked in the code of vLLM 0.33.0). So the 2B narrator, which needs about 12 GiB, waited for the memory of the largest model, and the 0.75 of `matrix.json` asked for 106 GB whatever the model.

**Decision (Rodrigo, 16 November).** Everything local for now, no API, even if it takes longer. What follows replaces the run plan of section 9 (plan B). The pairs, the prompts, the probes, the sampling, the model revisions and the vLLM version do not change.

**Each model waits for its own memory.** A model entry carries `gpu_memory_gb`, the GiB its engine takes (weights, activations and KV cache). The job waits for that much free memory plus 1 GiB, and the engine is sized to it. The budgets come from the model configurations. The KV cache is small in all of them: Qwen3.5 keeps keys and values in one layer of four (the others are linear attention), Gemma 4 in 10 global layers (its 50 sliding layers keep 1 024 tokens), GLM-4.7-Flash uses MLA and GPT-OSS a sliding window in half of its layers. A 40 960-token prompt takes 1.3 to 3.1 GiB of KV cache, so the weights decide.

| Class (`tier`) | Model | Role | As loaded | Weights (GiB, estimate) | Budget (GiB) |
|---|---|---|---|---|---|
| s | Qwen3.5-2B | narrator | bf16 | 4.5 | 12 |
| s | Qwen3.5-4B | narrator | bf16 | 9 | 18 |
| s | Qwen3.5-9B | narrator | bf16 | 18 | 28 |
| s | GPT-OSS-20B | judge of the three probes and of the sweep | MXFP4, as stored | 13 | 22 |
| m | Qwen3.5-27B | narrator (`qwen3.5-27b-fp8`) | FP8 online | 28 | 42 |
| m | Gemma-4-31B-it | narrator (`gemma-4-31b-it-fp8`) | FP8 online | 31 | 46 |
| m | GLM-4.7-Flash | robustness judge (`glm-4.7-flash-fp8`) | FP8 online | 30 | 42 |
| l | GPT-OSS-120B | reference judge of the three probes and of the sweep | MXFP4, as stored | 61 | 70 |

Classes s and m fit in the 54 GB that were free. In bf16 the three models of class m would need 65 to 73 GiB, as much as GPT-OSS-120B, which has no smaller version (its weights are already 4-bit).

**FP8 online for class m.** `quantization: fp8_per_channel` in vLLM: FP8 weights with one scale per output channel and dynamic per-token activation scales, the FP8_DYNAMIC recipe of llm-compressor. vLLM quantizes the same bf16 checkpoints, at the same revisions, layer by layer while loading, so the card never holds the bf16 model and nothing is downloaded. The ids carry `-fp8` and the paper has to state it. Checked on the laptop with a 0.5B model (weights from 0.93 to 0.59 GiB, same engine and version). Not checked yet: the H200 (the only GPU here with native FP8) and these three architectures. The load test (`fit`, below) checks both before any run is frozen.

**FP8 control.** `matrix_local_fp8_control.json`: Qwen3.5-9B narrated in FP8 on Tree-Cycles and judged by GPT-OSS-20B, to compare with its bf16 cells of the main run under the same judge. It measures what FP8 does to the three probes where both precisions fit, so the top of the scale ladder (bf16 up to 9B, FP8 at 27B) can be read.

**Judges.** GPT-OSS-20B judges everything now (three probes, and the Recourse sweep as the acting model). GLM-4.7-Flash in FP8 is the robustness judge of another family, as before. GPT-OSS-120B stays the intended primary judge: one job waits (up to 8 days) for 71 GiB free on a GPU and, once it starts, judges every narrator on the three datasets and the sweep with one load, so one window is enough. How the paper reads in each case:

- 120B runs: it is the primary judge, as planned. GPT-OSS-20B becomes a second size of the same family, and the agreement between the two (F1 correlation and MAE on Reconstruction, kappa on Consistency, change of the Recourse lift) joins the robustness block next to GLM.
- 120B never finds the memory: GPT-OSS-20B is the primary judge, supported by V0 (synthetic narratives with known content) and by its agreement with GLM. The Recourse flip rates depend on the acting model, so the sweep is reported for 20B and the text says it. Before settling for this, Rodrigo asks the administrators for a reservation of one H200 for two days, which is all 120B needs.

**How it runs** (`scripts/paper_probe_matrix.py`, tutorial in `RUNS_GIANRICO.md`):

- One run per dataset with every model (`lab/config/narratives/matrix_local.json`, runs `narr-local/<dataset>`).
- `fit` loads each model of classes s and m on the real GPU with its budget and answers the longest prompt of the pairs, before `prepare` freezes anything. A wrong budget or an architecture that FP8 online does not support shows there.
- `fleet --tier <class>` queues one memory class. A task is a chain: one model over the three datasets, loaded once, so a model that had to wait for memory keeps it until it has finished everywhere. The narrators' array first, then the evaluators' (the judges that share a model in one task, and each narrator's self-evaluation).
- Everything is idempotent. A narrator with its narratives written is skipped, a judge evaluates the cells (narrator, judge) without results whose narrator is done, and a claim file keeps two running jobs off the same work. A fleet can be launched again and only does what is missing. A larger class also queues the judges of the smaller ones, which then only evaluate the new narrators. A judge that starts before its narrators have finished ends at once, without loading and without an error cell.
- Two tasks of ours that see the same free memory would both start and one would fail. A lock per GPU makes one task at a time check the memory and load.
- `extend` adds to the prepared runs a model with a new id (a narrator at another precision if FP8 fails for one architecture, a judge that becomes available, later the API judges) without touching what is frozen or done. Its cells are simply pending for the next fleet.
- Order: class s on Tree-Cycles alone (the sanity check and the real times), then class s on the three datasets and class m, then class l when the five narrators are done.

**Judge validation V0.** `matrix_v0.json` has the same judges with the same budgets and the FP8 GLM, so V0 validates the judges as the matrix runs them.

**Checked and not checked.** Unit tests of the chains, the classes and the idempotence with scripted models (`tests/narrative_arms_unit.py`, `tests/paper_probes_unit.py`), the Slurm script against a simulated GPU (wait, timeout, late memory, three concurrent tasks on one card), a real load test with vLLM 0.33.0 on the laptop GPU (budget in GiB, FP8 online), and a dry run of the three classes over the real pairs. Nothing has run on the server yet: the budgets are estimates until `fit` prints vLLM's own numbers.

## 11. First results, 17 November 2026: Tree-Cycles from Gianrico's account

Gianrico's earlier queue (before plan C) finished on the H200 of compute-2-3, with a 92 000 MB free-memory threshold and `gpu_memory_utilization` 0.60: run `narr-matrix/tcr64-20b-h200-longwait`, the same frozen pairs as ours (content fingerprint `b1d70dd...`), narrators in bf16 with 4096 output tokens, judges GPT-OSS-20B and GLM-4.7-Flash in bf16, and self-evaluation. The analysis below reads his `matrix-summary.json` and the per-instance records.

**What ran.** Qwen3.5 2B, 4B, 9B and 27B narrated everything. Gemma-4-31B-it did not start (a KV-cache limit at startup, log not seen yet). Recourse failed in every cell with an oracle error: `nx.random_tree` was removed in NetworkX 3.4 and `GRTL-llm` has 3.7, so the Tree-Cycles dataset could not be rebuilt for the oracle. Fixed on 17 November (`random_tree` in `treecycles_rand.py`, the same draws as NetworkX 3.2.1: the dataset rebuilt with 3.7 is identical, and the oracle reproduces the 600 labels of the pairs). BBBP and AIDS replay their oracles under NetworkX 3.7 without changes.

**Narrator outputs.** Valid two-part answers: 77 % (2B), 84 % (4B), 85 % (9B), 94 % (27B). About half of the failures are answers cut at 4096 tokens, most of them repetition loops: the narrators trace cycles node by node inside the explanation field (thinking is off, so they reason there). The rest are malformed objects (duplicate fields, an object written twice, a missing empty field). Half of the valid answers are longer than 1024 tokens, so the plan's 1024 would have lost them: the local configurations now use 4096.

**Reconstruction is a function of the size of the edit set.** CTX-off/MODE-dict edge F1 with GPT-OSS-20B (GLM-4.7-Flash agrees to within 0.03 in every cell):

| Narrator | Minimized (median 1 edit) | Random subset (median 1.5) | Seed (median 113) |
|---|---|---|---|
| Qwen3.5-2B | 0.99 | 0.99 | 0.20 |
| Qwen3.5-4B | 0.99 | 1.00 | 0.25 |
| Qwen3.5-9B | 1.00 | 0.98 | 0.17 |
| Qwen3.5-27B | 1.00 | 0.99 | 0.23 |

On the seed arm precision stays high (0.85 to 0.98) and recall falls to 0.10 to 0.17: the narrative names the few edits that make or break a cycle and leaves out the hundred that do not matter. On Tree-Cycles the minimized and the random-subset arms are equally easy, so RQ5 cannot separate minimality from size here. CTX-on changes nothing. MODE-full scores 1.0 everywhere, because the judge reads the narrator's own `edits` field: under the two-part schema MODE-full measures copying, not the narrative (risk R3 of the paper's TODO).

**Consistency is near its ceiling.** With GPT-OSS-20B, over both arms, identity is 0.83 to 1.0, inversion 0.84 to 0.99 and renaming 0.85 to 0.97, the lowest value of each being Qwen3.5-2B. Only Qwen3.5-2B on the seed arm falls clearly (0.63 to 0.80). The domain text states the classification rule and how an edit makes or breaks a cycle, so the mechanism is given to the narrator. Most of the renaming drop is the judge's: in 7 of the 10 renaming verdicts that GPT-OSS-20B called incompatible for Qwen3.5-27B, the edges named in A, mapped through NODE MAPPING, are exactly the edges named in B (the judge compares raw indices at `reasoning_effort` low). V0 has to test the renaming case. Agreement between the two judges is 0.87 to 0.98, with kappa 0.14 to 0.47, low because almost every verdict is "compatible". Self-evaluation of the inversion test is within 0.06 of the external judges.

**Open.** Recourse has to be judged again (narratives unchanged). Gemma needs its log. Whether these bf16 narratives become the Tree-Cycles run of the paper, and so whether the 27B narrator and GLM stay in bf16 on the other datasets, is to be decided.

## 12. Decision of 17 November 2026: reuse every narrative

Gianrico's Tree-Cycles run becomes the Tree-Cycles run of the paper. Nothing in it is generated again. Its narratives (Qwen3.5 2B, 4B, 9B and 27B, bf16, 4096 output tokens) and its Reconstruction, Consistency and self-evaluation results are final. So that BBBP and AIDS are narrated and judged by the same models, the local matrix takes its settings:

- **Qwen3.5-27B and GLM-4.7-Flash in bf16** (ids `qwen3.5-27b` and `glm-4.7-flash`, as in his run), class `l`, 70 GiB each. Gianrico's jobs found 92 GB free within about three days, so 71 GiB is realistic. FP8 stays only for Gemma.
- **Gemma-4-31B-it in FP8** (`gemma-4-31b-it-fp8`, class `m`, 46 GiB). In bf16 it did not fit in 84 GiB. It is the only narrator in FP8, which the paper states. The FP8 control (Qwen3.5-9B) measures what FP8 does to the probes.
- **The model defaults of his run** (`gpu_memory_utilization` 0.6, which the per-model budget overrides, and 4096 output tokens), so the narrators' configuration is the same in the three runs.

What has to run, and nothing else:

| Dataset | Narrators | Judges |
|---|---|---|
| Tree-Cycles (his run, `narr-matrix/tcr64-20b-h200-longwait`) | Gemma FP8 | Recourse again for GPT-OSS-20B (default K and sweep) and GLM over the four Qwen models. Everything for Gemma. GPT-OSS-120B over all |
| BBBP, AIDS (`narr-local/<dataset>`) | All five | All |

Not repeated: the narrator answers that were cut or malformed (6 to 23 %). They are a property of each narrator and are reported as such, and drawing again only the failures would bias the sample. The prompts do not change either, although the narrators reason inside the explanation field, because Tree-Cycles is already narrated with them.

Code for this (`scripts/paper_probe_matrix.py`): a cell is complete when every probe of its judge has results, so `reset --probe recourse` moves the failed Recourse results to `<run>/archive/` and the next fleet runs only Recourse in those cells. `extend` also removes from a run the models that the configuration no longer has, if they produced nothing (the bf16 Gemma of his run). Checked on a copy of his run: extend, reset, and a Recourse pass with a stub judge under NetworkX 3.7 (no oracle error, the 48 Reconstruction and Consistency rows untouched).

## 13. Budgets from the logs, 17 November 2026: no FP8

Gianrico's logs give what each model really takes on the H200 (vLLM 0.33.0, `gpu_memory_utilization` 0.60, that is 84.2 of 140.4 GiB):

| Model | Weights (GiB) | KV cache left (GiB) | Rest: activations, CUDA graphs (GiB) |
|---|---|---|---|
| Qwen3.5-2B | 3.6 | 78.9 | 1.8 |
| Qwen3.5-4B | 7.9 | 74.0 | 2.3 |
| Qwen3.5-9B | 16.7 | 64.7 | 2.9 |
| Qwen3.5-27B | 50.1 | 30.6 | 3.6 |
| Gemma-4-31B-it | 57.9 | 22.6 | 3.7 |
| GLM-4.7-Flash | 55.8 | 25.2 | 3.2 |
| GPT-OSS-20B | 13.0 | 68.7 | 2.5 |

Gemma failed because one prompt of 40 960 tokens needs 28.9 GiB of KV cache in vLLM (about 740 KiB per token), and only 22.6 were left. The estimate of section 10, 1.3 to 3.1 GiB for its sliding-window layers, was wrong for this model in this vLLM. So FP8 weights do not solve Gemma: it would still need about 63 GiB. Every model now runs as in Gianrico's run, in bf16, and the FP8 control is dropped. Budgets, as weights plus the KV cache of one maximum-length prompt plus the rest plus a margin: Qwen3.5 2B, 4B and 9B 12, 18 and 28 GiB and GPT-OSS-20B 22 (class `s`), Qwen3.5-27B 60 and GLM-4.7-Flash 64 (class `m`), Gemma-4-31B-it 93 and GPT-OSS-120B 70 (class `l`). The cluster also has 80 GB cards (one of Gemma's earlier attempts got one), so classes `m` and `l` are queued on the H200 node, and a task whose model needs more than its card holds ends at once with exit status 4 instead of waiting 8 days.

Free memory seen by the waiting jobs, every five minutes: median 46.9 GiB, 90th percentile 56.9 GiB, maximum 139.8 GiB, over 755 samples. The samples come only from jobs that were waiting, so they undercount the free periods (two of Gianrico's jobs found 90 GiB on 16 November). Class `s` fits in the usual free memory. Classes `m` and `l` need the less common windows. If Gemma finds no 94 GiB in a week, the fallback is an FP8 KV cache, which halves its 28.9 GiB.

## 14. Recourse on Tree-Cycles, 19 November 2026: GPT-OSS-20B

Gianrico's job of 18 November (one load of GPT-OSS-20B, 9 h 07 min) judged Recourse for the four Qwen narrators at the record budget (K = the number of edits of the minimized counterfactual, for both arms) and at the sweep K = 1, 2, 3, 5 and 8. All 24 conditions have results and none has an `oracle_error`, so the NetworkX fix of section 11 holds. Reminder of the probe: the judge sees the factual graph, the ORIGINAL EDITS, the domain text and the target class, and proposes a different edit set of at most K edits, once with the narrator's explanation and once without it. A proposal succeeds when the oracle gives the target class. The minimized arm runs at every K, and the seed arm only at the record budget.

He ran the code of the afternoon of 17 November, so his run lists Gemma as `gemma-4-31b-it-fp8`. `extend` with the current configuration puts it back in bf16 and leaves the twelve finished cells alone (checked on a copy of the run: `{'complete': 12, 'error': 0, 'pending': 18}`). His GLM load test failed because vLLM found 12.8 GiB free at startup: another user took the memory in the minute between our check and vLLM's. Since this update the Slurm script recognizes that error and waits for the memory again (at most 50 times).

Minimized arm, the four narrators pooled (400 pairs per K; unparsed narratives count as failures in both arms):

| K | With explanation | Without | Difference | Only with : only without | McNemar p |
|---|---|---|---|---|---|
| record | 0.69 | 0.53 | +0.16 | 80 : 15 | < 0.0001 |
| 1 | 0.47 | 0.48 | -0.01 | 6 : 11 | 0.33 |
| 2 | 0.54 | 0.48 | +0.05 | 28 : 7 | 0.0005 |
| 3 | 0.67 | 0.51 | +0.16 | 75 : 11 | < 0.0001 |
| 5 | 0.69 | 0.53 | +0.16 | 82 : 17 | < 0.0001 |
| 8 | 0.72 | 0.56 | +0.16 | 86 : 21 | < 0.0001 |

At the record budget, per narrator: Qwen3.5-2B +0.12 (p 0.017), 4B +0.18 (p < 0.001), 9B +0.08 (p 0.10), 27B +0.27 (0.88 against 0.61, p < 0.001). The larger narrator helps more, as in Reconstruction.

The effect comes entirely from one direction. Going from a tree to class 1 (49 of the 100 pairs) takes one added edge anywhere, and both arms succeed 95 to 98 % at every K. Going from class 1 to a tree (51 pairs) needs one removed edge per cycle, and the minimized counterfactual removes exactly that many (record budget 1 to 5, usually 3). A proposal that removes fewer edges than the original never succeeds (0 of 342 with the explanation, 0 of 664 without). Without the explanation the judge usually removes a single edge (612 of its 1018 proposals), and with it the judge removes one per cycle that the explanation describes. Success towards the tree class: 0.63 against 0.28 at the record budget, 0.60 to 0.70 against 0.23 to 0.31 at K = 3, 5 and 8. Among proposals that remove the right number of edges the explanation still helps (0.75 against 0.64), since it says where the cycles are. The judge sees ORIGINAL EDITS in both arms, so this is information beyond the edit list: how many cycles there are and which edges close them.

At K = 1 and 2 the sweep is capped by the task, not by the explanation. Only 32 of the 178 tree-bound pairs have one cycle and 62 have at most two, so 0.18 and 0.35 are the ceilings, and K = 1 gives 0.17 in both arms. With the explanation the judge more often refuses an impossible budget (52 of its 59 empty proposals have K below the number of cycles), which counts as a failure here. The explanation also costs something: 72 proposals with it (17 without) remove an edge the graph does not have, and 48 of the 72 take that edge from the explanation, which described a cycle that is not there.

The seed arm gives 0.35 in both arms. Its budget is the minimized size (1 to 5 edits) while its original has about 110 edits, which a proposal may not reuse. Towards class 1 both arms succeed 138 of 168 times. Towards the tree class almost nothing works (4 and 3 of 182): the edges that break the cycles are mostly among the seed's 110, so two thirds of the proposals are `reused_original`. The condition says little about the explanation and can stay out of the main table.

For the paper: on Tree-Cycles Recourse shows that the explanation carries usable information beyond the edit list, which Reconstruction cannot show there (section 11: it is near its ceiling). It does so only for the direction that requires knowing the structure, and only from K equal to the number of cycles. Report the record budget and K ≥ 3, with the direction split. GLM-4.7-Flash (class `m`) and GPT-OSS-120B (class `l`) will say whether the effect depends on the judge.

## 15. Classes s and m on the three datasets, 6 December 2026: what the molecules say, and an oracle that decides through chemistry

Gianrico's batch of 6 December (`narr-results-qwen-2026-12-06.tar.gz`, not versioned): classes `s` and `m` finished on Tree-Cycles, BBBP and AIDS. The four Qwen3.5 narrators (2B, 4B, 9B, 27B) are judged by GPT-OSS-20B (default budget, and the K sweep on Tree-Cycles and BBBP), GLM-4.7-Flash, and themselves (Consistency inversion, Tree-Cycles and BBBP). Class `l` failed: GPT-OSS-120B ended every cell with "Engine core initialization failed" and Gemma produced nothing, because the memory a task found at launch was gone when vLLM loaded. The K sweep and the self-evaluation are empty on AIDS by design (their `source_filter` lists Tree-Cycles and BBBP).

**Narrators.** Valid two-part answers: Qwen3.5-2B 0.58 to 0.73, 4B 0.82 to 0.88, 9B 0.78 to 0.94, 27B 0.95 to 1.00 over the three datasets.

**Reconstruction on molecules needed an atom-level score.** Two things made the strict score (column by column, exact transition) measure the encoding instead of the narrative. First, the judges write chemical changes as a chemist would ("hybridization": "SP2" to "SP3", "element": "O" to "C", or quoted numbers), which the strict parser rejects whole: 5 to 65 of 100 answers per cell, and not at random (on AIDS, 54 of 100 for Qwen3.5-27B's narratives against 5 for 2B's). Second, the truth holds columns no narrative states: on AIDS, 651 of the 991 feature columns the minimized counterfactuals change are the drawing coordinates (x, y) or the element code `chem`, and on BBBP 57 of 787 are the atom index `Idx` (BLS-F's substitutions copy whole rows). `src/utils/semantic_features.py` turns the truth and the judge's answer into the same atom events (element, aromaticity, hybridization, hydrogens, charge, chirality; one event per one-hot group; coordinates and indices out on both sides), and `scripts/narr_rescore.py` scores the saved answers again without any model. Unreadable answers fall to 0 to 7 of 100. Overall F1 (edges and atom events, an unreadable answer is 0), GPT-OSS-20B, minimized arm:

| | 2B | 4B | 9B | 27B |
|---|---|---|---|---|
| BBBP | 0.65 | 0.77 | 0.80 | 0.81 |
| AIDS | 0.65 | 0.69 | 0.66 | 0.82 |

The seed arm stays far below (BBBP 0.27 to 0.44, AIDS 0.39 to 0.67). Minimized against random subset of the same size (paired, atom F1): BBBP 0.74 against 0.58 with GPT-OSS-20B (p ≈ 10⁻⁹) and 0.69 against 0.62 with GLM (p ≈ 10⁻⁴); AIDS 0.60 against 0.52 (p 0.01) and 0.58 against 0.54 (p 0.19). The strict score had AIDS at 0.40 against 0.20, an artefact of the coordinates. Minimality matters beyond size on BBBP, weakly on AIDS. Tree-Cycles is unchanged (no features).

**Consistency separates narrators on molecules** (on Tree-Cycles it stays near its ceiling). GPT-OSS-20B, minimized arm, 2B to 27B: AIDS inversion 0.51, 0.72, 0.72, 0.97, renaming 0.44, 0.58, 0.76, 0.77; BBBP inversion 0.81, 0.88, 0.89, 1.00. GLM gives the same order, self-evaluation is a little more lenient.

**Recourse on molecules is at the floor.** Minimized arm, GPT-OSS-20B, record budget: BBBP 0.04 with the explanation against 0.08 without, AIDS 0.01 and 0.01 (Tree-Cycles 0.69 and 0.53). Valid proposals reach the target only 9 to 13 % of the time on BBBP and 1 to 2 % on AIDS, and the BBBP sweep (K = 1 to 8) stays at 0.03 to 0.06. GLM-4.7-Flash is no Recourse judge: it reuses the original edits in about half of its proposals.

**The ceiling, without any judge** (`scripts/narr_recourse_ceiling.py`): for each minimized pair, 40 random proposals (edge removals and additions, atom substitutions) and 40 proposals that repeat the original edits elsewhere (same edge between the same elements, same atom transition on another atom of the same element), under Recourse's rules, scored by the replayed oracle. GCN of BBBP: 0.07 random against 0.07 rule-following at K (0.11 and 0.08 at 2 K, 0.25 and 0.08 at the seed's size); AIDS 0.01 against 0.02. Following the explanation literally is no better than editing at random: the GCN changes class with edits that only work in their exact place, so no judge can transfer them. Also, 19 of 102 minimized pairs on BBBP and 43 of 100 on AIDS delete atoms, which Recourse does not allow.

**An oracle that decides through chemistry.** `src/oracle/custom/oracle_mol_descriptors.py`: a logistic regression (balanced classes, C 0.1) on eleven descriptors computed from the same graph the GCN reads (`src/utils/mol_descriptors.py`: Ertl polar surface area, hydrogen-bond donors and acceptors, heavy atoms, carbons, aromatic atoms, halogens, sulfur, charged atoms, rings, sp3 fraction of the carbons; hydrogens estimated by placing double bonds with a matching, since the graph has no bond orders). Against RDKit on the SMILES of the 2039 molecules: heavy atoms, acceptors, aromaticity and rings agree on 98 to 100 %, the polar surface area correlates 0.999, the donors agree exactly on 90 %. Accuracy on fold 0's test (102 molecules) 0.84, balanced 0.80 (GCN 0.89 and 0.87), 85 % agreement with the GCN. Its coefficients are the textbook ones: donors −0.82, polar surface −0.66, sulfur and acceptors −0.26, halogens +0.17, rings +0.29 (positive means crossing the barrier). The pairs pass with it (`lab/config/narratives/pairs/bbbp/generate_minimize0_desc.jsonc`, scope `narr-bbbp-desc_dce_lclsf`, DCE and BLS-F as for the GCN) gives 102 pairs, minimized median 4.5 edits, 8 of them deleting atoms, content fingerprint `f99ea5c8fddd...` on Rodrigo's machine. Its ceiling: 0.08 random against 0.32 rule-following at K; per molecule the difference is 0.24 (95 % bootstrap interval 0.18 to 0.31, rule wins 63 times and loses 16) against 0.006 (−0.02 to 0.03) with the GCN.

**An internal control with Claude models** (not for the paper; protocol and tools in `PLAN_RECOURSE_ORACLE.md`). On 30 fold-0 molecules, the same for both oracles, blind subagents narrated the pairs with the matrix's own narrator prompt (Claude Haiku, Sonnet and Opus) and Claude Fable judged Recourse with the probe's own prompt; `scripts/narr_subagent_probe.py` replays the answers through `run_saved`, so parsing, budget, reuse and oracle are the probe's. Each agent read only its case file (audited from the transcripts). With the full domain text, Fable succeeds 0.13 to 0.17 with the explanation and 0.30 without on the GCN, and 0.37 to 0.50 against 0.43 on the descriptor oracle: the explanation adds nothing, because the domain text both arms receive already states the mechanism ("adding polar or charged groups ... tends to reduce permeability") and the control applies it. With the mechanism removed from the domain text the judge sees (both arms; the narrator had it), Opus's narratives:

| Oracle | With explanation | Without | Difference | Only with : only without | Sign test |
|---|---|---|---|---|---|
| GCN | 0.13 | 0.17 | −0.03 | 2 : 3 | 1 |
| Descriptors | 0.57 | 0.30 | +0.27 | 10 : 2 | 0.039 |

The contrast between oracles is +0.30 (95 % bootstrap 0.00 to +0.57). The explanation is usable for acting exactly when the oracle decides through the mechanism it tells. Thirty molecules and a variant chosen after the first result: it needs the matrix's own models and more molecules before it goes anywhere near the paper.

**Decisions.**

- Recourse gets a `domain` condition: `"blind"` gives the judge the domain text without its mechanism (`probe_common.blind_domain`: the MECHANISM paragraph and any sentence on what the class "is driven by"), in both arms. Existing condition tags do not change (`_domain-blind` is appended only for the new one).
- A judge entry `gpt-oss-20b-blind` (the same model as `gpt-oss-20b`, so it shares its load) runs only that condition, on the BBBP pairs of both oracles (`source_filter`).
- A new run `narr-local/bbbp-desc` on the descriptor oracle's pairs, with the matrix configuration of the other runs: all narrators, all judges, and the blind condition. With `narr-local/bbbp` (GCN) it gives the controlled comparison: same molecules, narrators and judges, two oracles.
- For the paper, if the matrix confirms it: Recourse measures whether an explanation carries a mechanism the oracle uses, which needs an oracle that decides through a transferable mechanism. The GCN of BBBP does not, the descriptor oracle does, and Tree-Cycles' GCN does (cycles). Reconstruction and Consistency keep comparing narrators.

The other findings of this batch went to the PhD repository as reports (tasks B2, B3, B4, E4 and A1, 6 December 2026).

## 16. Class l and the shared H200, 9 December 2026: why Gemma and GPT-OSS-120B never load

Gianrico launched the batch of section 15 on 6 December (classes `s` and `m` queued, the descriptor-oracle pairs and `narr-local/bbbp-desc` prepared, fingerprint `f99ea5c8fddd` matching ours, `extend` adding `gpt-oss-20b-blind` to the three old runs). Class `l` failed again, and his logs say why.

**One cause, three messages.** Another user's job on compute-2-3 releases about 33 GiB for a few minutes and takes it back. A task of ours that starts on that trough loses the memory while its weights are still loading, and vLLM reports it differently depending on how far the load had got:

| When it dies | Message | Caught by the 19 November retry |
|---|---|---|
| vLLM's own startup check | "Free memory on device ... less than desired GPU memory utilization" | yes |
| KV cache sizing, after the weights are in | "28.92 GiB KV cache is needed, which is larger than the available KV cache memory (1.17 GiB)" | no |
| Any allocation while loading | "torch.OutOfMemoryError: CUDA out of memory" | no |

Gemma (548170) hit the first and then the second, GPT-OSS-120B (548174) hit the first twice and then the third, and both tasks ended instead of waiting again. The two logs of 1 December (546916, 546918) show the same pair of endings.

**What the windows look like.** Across the four logs, the free memory sampled every minute is a cycle: a trough where the card has about 67.7 GiB free, and a window where it has about 100 GiB. The windows recur every 30 to 38 minutes and last from 2 to 10 minutes. Loading Gemma takes 356 s for its 58.25 GiB of weights over NFS, plus profiling, which is about 10 minutes from start to the KV cache sizing, and GPT-OSS-120B's 60.77 GiB take about the same. The windows are the same size as the loads, which is why every attempt was a coin flip.

**What the models need against what the card offers at the neighbour's peak (67.7 GiB free):**

| Model | Budget | Weights | KV cache for one 40 960-token prompt | Fits at the peak? |
|---|---|---|---|---|
| Gemma-4-31B-it | 92.6 GiB | 57.9 | 28.9 | no, by 25 GiB |
| GPT-OSS-120B | 69.7 GiB | 60.8 | about 6 | no, by 2 GiB |

The context cannot be cut to save KV cache: the longest prompts really are that long (Qwen tokenizer, over the frozen pairs: Tree-Cycles max 8974 tokens, BBBP 34 577, AIDS 35 557, BBBP with the descriptor oracle 34 653), so 40 960 with 4096 of output is the right size and a smaller context would drop the longest instances from the sample.

**Changes (`scripts/slurm_paper_probes.sh`).**

- The retry matches the three messages. A failure that matches is only treated as the race if, once our own process has released its memory, the card still does not have the model's budget free. If the card is idle and the model still did not fit, its budget is genuinely short: the task ends with exit status 5 and says so, instead of retrying for days.
- A task starts only after `STABLE_CHECKS` consecutive samples with enough memory (3 by default, one a minute), so a two-minute trough no longer starts a ten-minute load. Checked with a scripted GPU over the four cases: the short window is skipped and a lasting one starts, the KV cache failure and the CUDA out-of-memory retry while another job holds the memory, and the same failure on an idle card exits 5.

**What this does and does not fix.** GPT-OSS-120B needs about 8 minutes (2 of stability plus 6 of loading) against windows of 2 to 10, so it now has a real chance where before it was spending its attempts on troughs. Gemma needs about 12 and the windows never reach that, so it will keep waiting. For Gemma the options are a reservation of the node from the admins, which is the clean one, or giving up on it as the second narrator family. Nothing else is cheap: its weights alone are 57.9 GiB, so even a KV cache in lower precision leaves it above what the card offers while the neighbour is at its peak.

## 17. Class l moves, then waits, 14 December 2026

**Where it runs.** Class `l` failed twice for memory in Gianrico's account (section 16) and moved whole to Rodrigo's account, whose quota rose to 512 GB the same day. Gianrico keeps classes `s` and `m` and sends a zip of the four runs; that copy is the one the tables are made from (`RUNS_RODRIGO.md`, last section).

**What the cards are.** One-minute jobs from Rodrigo's account: compute-2-3 has a `dslow`, a `fast` and a `mid` GPU, the `mid` one an H200 NVL (143 771 MiB, MIG with one full-size instance); compute-0-3's `fast` GPUs are A100 80GB PCIe (81 920 MiB). Slurm allocates the card, not its memory: the `mid` H200, free for Slurm, had 142 825 MiB in use, and the A100 of a `fast` job already held 35 627 MiB of another process. The "neighbour" of section 16 is this, and it is not particular to one node. The `fast` card of compute-2-3 was allocated to another user's job until 16 December.

**Decision (Rodrigo).** Class `l` goes last. The paper is finished without Gemma-4-31B-it and GPT-OSS-120B, read as section 10 foresaw (GPT-OSS-20B primary judge, supported by V0 and by its agreement with GLM, Qwen3.5 the only narrator family), and the tutors decide whether the second family and the larger judge are needed. If they are, the reservation has to be of a whole H200 node with nothing else on it.

**Added meanwhile.** `gpt-oss-20b-sweep-blind`: the Recourse budget sweep (K of 1, 2, 3, 5, 8) with the domain text blind on the two BBBP runs, for the paper's open item on the budget under the descriptor oracle; with the full domain text the gain is zero by construction there, so the sweep runs blind on both oracles to keep them comparable.

**Gemma-4-12B-it judges without thinking (15 December).** The second Recourse judge first ran with thinking on (temperature 1.0, top_p 0.95, 4096 tokens), on the Tree-Cycles pilot over the Qwen3.5 narratives (array 548573, A100). In 3 h 50 min it wrote 48 records, about 4 minutes each, and 137 of its 150 calls ended still inside the thinking channel at 4096 tokens: no answer, `judge_unparsed`. Only 12 answers were read (8 %). A budget of 16 384 tokens would make Recourse alone take weeks. Both Gemma judges (`gemma-4-12b-it-judge`, `-judge-blind`) now answer with thinking off, like the narrator, the same sampling otherwise. The thinking cells of the pilot produced no summary, so `extend` archived them (`archive/` of the pilot run) and added the judges again under the same ids. Consequence for the paper: the second Recourse judge decides without reasoning, the primary one (GPT-OSS-20B) with low effort.

**The memory wait read the wrong card (15 December).** In the same pilot the narrator (array 548574, Slurm card index 4) waited four hours for 41 984 MiB and started a minute after the judge was cancelled. Inside a job, `nvidia-smi -L` shows two A100s of compute-0-3, each split into one full-size MIG instance (`1c.7g.80gb`), and only the job's own instance under its card. CUDA sees that instance as device 0 (`CUDA_VISIBLE_DEVICES=0`), but `nvidia-smi -i 0` is the node's first physical card. The narrator's instance was on card 1 and it read card 0, where the judge (index 3) was loaded; both logs show card 0's UUID. `slurm_paper_probes.sh` now takes the card that holds the job's instance (`physical_gpu`), and the per-user lock is keyed on that card's UUID. Two consequences. The readings of "what the cards are" above came from the same kind of query and may describe the node's first card, not the job's. And the memory failures of class `l` in Gianrico's account (section 16) may have the same cause, a wait on one card and a load on another, rather than a neighbour on the H200: to be checked in his logs before the tutors decide on class `l`.

## 18. A difficulty axis that scales, agreed 21 December 2026 (to run after the current batch)

**Why.** The benchmark is already partly saturated and a frontier reader saturates it further. Reconstruction on the minimized arm is at 1.00 for GPT-OSS-20B and GLM on Tree-Cycles, and Claude Fable answers Recourse there at 1.00 with the explanation and 1.00 without it, against 0.88 and 0.61 for GPT-OSS-20B on the same instances. What still orders the models today is the seed arm (strict edge F1 between 0.15 and 0.74) and the molecules. One more generation of models could take those too, and then the benchmark stops separating anything.

**What saturation costs and what it does not.** A saturated benchmark is still cited for its methodology and for what it measured at the time, so this is not a threat to the paper. It is a threat to the instrument's useful life, and the cure is cheap only if it goes into the design now: a benchmark whose difficulty can be re-levelled survives a model generation, one with fixed difficulty does not.

**What to run.** An axis along which difficulty grows, measured with the probes already in place, so that the same protocol can be re-levelled instead of rewritten:

- Graph size: Tree-Cycles at 64 nodes is the current point. Add larger ones, and report where each model's curve falls off rather than a single number.
- Number of edits in the counterfactual: the seed arm is already the hard end of this and it is where the discrimination lives today. Make it an axis rather than one arm.
- Oracle difficulty: ordered by an independent measure fixed before seeing the results, not post hoc by how badly the models did. The transferability ceiling (`scripts/narr_recourse_ceiling.py`) is a candidate, since it is computed without judges.

**What it buys the paper.** A table of where each model stops instead of a table of whether it passes, which is what lets a reader re-level the benchmark for a model that does not exist yet. It also answers the reviewer who notices the 1.00 cells.

**Open check, cheaper and first.** A frontier reader has never been run on Reconstruction or Consistency, only on Recourse. If it saturates those as well, the axis above is not optional. That check is a few hundred calls on one narrator and should come before the rest.

## 19. The opaque domain, 21 December 2026

**What was missing.** Recourse ran in two conditions, with the full domain text and with it "blind", and blind only drops the MECHANISM paragraph. The DOMAIN paragraph still names the dataset and the task, and in Tree-Cycles it states the rule outright ("class 1 if and only if it contains at least one cycle"). So a judge that knows the field reconstructs the mechanism from what is left, which is what Claude Fable did on BBBP: 0.47 without any explanation, above the 0.32 the ceiling gives for following the descriptor oracle's rule.

**The condition added.** `opaque` (`probe_common.opaque_domain`) takes the domain out: what the data represents, what the classes mean and the mechanism all go, and only what a solver needs to propose a well-formed edit stays (whether the graph is directed). Checked on the real texts of Tree-Cycles, BBBP and AIDS that no word of the domain survives. The ladder is now full, blind, opaque, and the judge's prior knowledge is the axis.

**Why it matters beyond the probe.** This is the black-box setting the line claims to serve: an oracle whose subject matter is not disclosed, an instance, and what was learned from the two. If the explanation's gain grows as the domain is withdrawn, the probe measures what it says it measures and the result transfers to a domain the reader has never seen, which no amount of model progress takes away. It is also the reader-side counterpart of the difficulty axis of section 18: section 18 makes the graph harder, this makes the reader more ignorant.

**What is queued.** `gpt-oss-20b-opaque`, the same judge and arm as `gpt-oss-20b-blind` (minimized, budget of the record) with `domain: opaque`, over every run and every narrator, so the three conditions are comparable cell by cell.

**What to expect, written before the results.** The gain should be largest here and smallest with the full text, and the control arm should fall in every cell. The risk worth naming: with no domain at all, a narrative written in domain terms ("a polar group near the ring") may be unusable, and then both arms fall and the gain does not appear. That outcome is informative too, and it would say the explanations depend on a shared vocabulary rather than on the structure they describe.
