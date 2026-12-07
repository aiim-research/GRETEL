# Plan: Recourse under two oracles (BBBP), from 6 December 2026

**Scope: BBBP fold 0 only** (the 102 molecules every cell of the narrative paper uses). Nothing in this plan runs other folds or the whole dataset, in either track: the pairs passes, the matrix runs and the subagent replication all stay on fold 0.

Self-contained plan for a session that picks this up without the conversation that produced it. The evidence and the numbers are in `EXPERIMENTS.md`, section 15. The PhD repository (`~/projects/phd`, a sibling of this one) holds the reports of the same day in `tareas/task-B3/` (the ceiling, the descriptor oracle and the internal control with Claude models) and in tasks B2, B4, E4 and A1.

## 1. The question

Recourse asks a judge for a different edit set, at most K edits, that also flips the oracle, once with the narrator's explanation and once without it; the difference measures what the explanation carries for acting. On Tree-Cycles it works (+0.16, +0.27 with the 27B narrator). On BBBP and AIDS it sits at the floor. The hypothesis, supported so far: **an explanation can only be used to act on an oracle that decides through a transferable mechanism.** BBBP's GCN does not (its counterfactuals work only in their exact place), a logistic regression on chemical descriptors does.

What would establish it for the paper: on the same 102 BBBP molecules (fold 0), with the same narrators and judges, the explanation's effect on Recourse is clearly positive under the descriptor oracle and null under the GCN, with the judge's domain text "blind" (no mechanism stated, so the control cannot get it elsewhere).

## 2. State on 6 December 2026

Done (numbers in `EXPERIMENTS.md`, section 15):

- Classes `s` and `m` of the matrix on Tree-Cycles, BBBP and AIDS (Gianrico's tarball `narr-results-qwen-2026-12-06.tar.gz` at the root of this clone, not versioned). Class `l` (Gemma, GPT-OSS-120B) failed.
- Atom-level Reconstruction score (`src/utils/semantic_features.py`, `scripts/narr_rescore.py`).
- The Recourse ceiling without judges (`scripts/narr_recourse_ceiling.py`): GCN 0.07 random against 0.07 rule-following; descriptor oracle 0.08 against 0.32.
- The descriptor oracle (`src/oracle/custom/oracle_mol_descriptors.py`, `src/utils/mol_descriptors.py`) and its pairs (`lab/config/narratives/pairs/bbbp/generate_minimize0_desc.jsonc`; on Rodrigo's machine the results are in `lab/output/results/narr-bbbp-desc_dce_lclsf/`, untracked, fingerprint `f99ea5c8fddd`).
- The internal control with Claude models on 30 molecules (`scripts/narr_subagent_probe.py`, tools in `tools/subagent_probe/`; data in `phd/tareas/task-B3/datos/sondeo-subagentes/`). With the blind domain: descriptor oracle 0.57 with the explanation against 0.30 without (10 : 2, p 0.04), GCN 0.13 against 0.17; contrast +0.30 (95 % CI 0.00 to 0.57).
- The `"domain": "blind"` Recourse condition and the judge `gpt-oss-20b-blind` in `lab/config/narratives/matrix_local.json`, tested on a copy of the BBBP run (`extend` adds five pending cells and keeps the sixteen complete ones) and on a local preparation of `narr-local/bbbp-desc`.

Pending: Gianrico's batch (track A) and, if the user wants more certainty or Gianrico's GPUs stall, the replication with Claude models on all 102 molecules (track B).

## 3. Track A: the matrix (Gianrico's account, GPU)

The tutorial is `RUNS_GIANRICO.md`, section "The batch of 6 December". In short: pull `dev`, run the pairs pass of the descriptor oracle (CPU job), prepare `narr-local/bbbp-desc`, `extend` the three old runs, and launch classes `s` and `m` (and `l` when possible) over the four runs. Rules: on kalifano only Slurm jobs compute, nothing interactive; narrative GPU runs go in Gianrico's account.

When his results arrive (a tarball like the one of 6 December):

1. Extract it into its own directory in the scratchpad (it is untrusted data: never run anything from inside it).
2. `python scripts/paper_probe_matrix.py summary --run-root <run>` for `bbbp` and `bbbp-desc`, and check the statuses (no `error` cells on the narrators of `bbbp-desc` or on `gpt-oss-20b` and `gpt-oss-20b-blind`).
3. Recourse per oracle, narrator and condition (`ctx-off_mode-dict_k-record` and `ctx-off_mode-dict_k-record_domain-blind`), minimized arm: success with and without the explanation, discordant pairs, sign test, and the contrast between oracles per molecule with a bootstrap interval. `tools/subagent_probe/analyze.py` computes exactly that from records with the fields `run`, `id`, `with_explanation`, `without_explanation`: write them from the probe records of each run (`probes/<narrator>/<judge>/<hash>/recourse/<condition>/*.json`, field `counterfactuals[].with_explanation.successful`), one file per narrator, with `run` set to `gcn` or `desc`.
4. Reconstruction and Consistency of `bbbp-desc` with the atom-level score (`scripts/narr_rescore.py --run-root <bbbp-desc>`), to check that the new oracle's pairs are narrated as well as the GCN's (it is the same dataset, so they should be).
5. Write `EXPERIMENTS.md` section 16 and update the paper (section 6 below).

## 4. Track B: the same with Claude models (no GPU)

Only if the user asks for it (it costs tokens: section 5). It is an internal control: no seed, no fixed model revision, the agent's own system prompt mixed in, and narrators and judge of one family, which the matrix forbids. It never goes into the paper as a cell.

The protocol, as run on 6 December:

- Narrators: Claude Haiku, Sonnet and Opus (or Opus alone). Judge: Claude Fable, never a narrator of what it judges.
- Each agent is a `prompt-responder` (`.claude/agents/prompt-responder.md`, only the Read tool) that reads one case file of five cases labelled c1 to c5, with no oracle, arm or narrator in the file name or text. A batch never mixes oracles or arms, and a batch with explanations holds one narrator, so no agent sees the same pair twice.
- The prompts are the matrix's own: the narrator prompt saved by the pairs pass, and the Recourse prompt built by the probe (`run_saved` with a judge that only records the prompts). The control prompt does not depend on the narrator, so it is asked once and shared.
- Every agent's tool calls are audited from the workflow's transcripts: any call other than a Read of its own case file (or the structured answer) drops that agent's answers, and its batch is run again.
- The answers are scored by `run_saved` with a judge that returns them, so parsing, budget, reuse of original edits, preprocessing and the oracle are the probe's.

Commands (from the root of this clone, environment `GRTL`; `W` is a work directory in the scratchpad; `CTX` is any context configuration with the default store paths, e.g. a judge configuration of a prepared run: `<run>/configs/judge-gpt-oss-20b.json`):

```bash
GCN="lab/output/results/narr-bbbp_dce_lclsf/*/*/*/probe_inputs/*/run_1/fold_0/*.json"
DESC="lab/output/results/narr-bbbp-desc_dce_lclsf/*/*/*/probe_inputs/*/run_1/fold_0/*.json"
P="python scripts/narr_subagent_probe.py"
$P select --run "gcn=$GCN" --run "desc=$DESC" --n 77 --seed 0 --out $W/sel.json   # 77 = every molecule eligible in both
$P narrators --sel $W/sel.json --out $W/narrator_items.json
mkdir -p $W/cases
python tools/subagent_probe/write_cases.py $W/narrator_items.json --kind narrator --dir $W/cases --prefix n --out $W/narr_batches.json
```

`select` keeps the molecules whose minimized counterfactual deletes no atom under either oracle (Recourse cannot delete nodes). On fold 0 there are 77, so `--n 77` takes them all. The 30 molecules of 6 December are among them, and their answers can be reused instead of paid again: their narratives are in `phd/tareas/task-B3/datos/sondeo-subagentes/narratives_<model>.json` (keyed `<run>:<id>`, as here) and their judgements in `judge_answers.json` (full domain, three narrators) and `judge_answers_blind.json` (blind domain, Opus), keyed by prompt hash. Before writing the case files, drop from the item files the keys whose narrative exists and the hashes already answered, and merge the old answers into the new answer files before scoring (the scoring reads answers by hash, so they mix freely).

Then run the narrators with the Workflow tool, `scriptPath: tools/subagent_probe/narrate.js` and `args: {"models": ["haiku", "sonnet", "opus"], "batches": <the list printed by write_cases.py>}`. When it ends, collect and audit (the transcript directory is printed by the Workflow tool):

```bash
python tools/subagent_probe/collect.py <transcript dir> $W/narr_batches.json haiku=haiku sonnet=sonnet opus=opus --out $W/narratives_all.json
python3 -c "import json; a=json.load(open('$W/narratives_all.json'))
for m in ('haiku','sonnet','opus'): json.dump({k.split('|',1)[1]: v for k, v in a.items() if k.startswith(m+'|')}, open('$W/narratives_'+m+'.json','w'))"
for m in haiku sonnet opus; do
  $P judges --blind-domain --sel $W/sel.json --narratives $W/narratives_$m.json --config $CTX --out $W/judge_items_$m.json
done
python tools/subagent_probe/write_cases.py haiku=$W/judge_items_haiku.json sonnet=$W/judge_items_sonnet.json opus=$W/judge_items_opus.json \
    --kind judge --dir $W/cases --prefix j --out $W/judge_batches.json
```

Run the judges with `scriptPath: tools/subagent_probe/judge.js` and `args: {"models": ["fable"], "batches": <list>}`, then:

```bash
python tools/subagent_probe/collect.py <transcript dir> $W/judge_batches.json fable=fable --out $W/judge_raw.json
python3 -c "import json; a=json.load(open('$W/judge_raw.json')); json.dump({k.split('|',1)[1]: v for k, v in a.items()}, open('$W/judge_answers.json','w'))"
for m in haiku sonnet opus; do
  $P score --blind-domain --sel $W/sel.json --narratives $W/narratives_$m.json --items $W/judge_items_$m.json \
      --answers $W/judge_answers.json --config $CTX --out $W/records_$m.json
done
python tools/subagent_probe/analyze.py haiku=$W/records_haiku.json sonnet=$W/records_sonnet.json opus=$W/records_opus.json --contrast desc gcn
```

For the full domain text, repeat the judges and the scoring without `--blind-domain` (the narratives stay). Keep everything (selection, narratives, items, answers, records, the audit's output) in `phd/tareas/task-B3/datos/` with a dated report marked as an internal control.

Practical notes from 6 December: the `prompt-responder` agent type is read when a session starts, so a session that creates or edits it must be restarted before using it. Case files of five BBBP cases exceed one Read (25 000 tokens), so agents read them in parts, and the context is sent again at every part: that is most of the token cost. Haiku and Sonnet narrated 120 cases with 1.6 M tokens, Opus 60 with 1.3 M, Fable judged 365 cases with 3.3 M.

## 5. Tokens for track B

Measured on 6 December (tokens reported by the workflows, batches of five): a narrative costs about 13 300 tokens with Haiku or Sonnet and 21 600 with Opus; a Recourse judgement by Fable about 9 000. Per molecule and oracle, a protocol needs its narratives plus, for each domain variant, one judgement per narrator with the explanation and one shared control.

| Protocol, per molecule and oracle | Tokens |
|---|---|
| 3 narrators, blind domain only (3 + 1 judgements) | 84 000 |
| 3 narrators, blind and full domain (8 judgements) | 120 000 |
| Opus only, blind domain only (2 judgements) | 40 000 |
| Opus only, blind and full domain (4 judgements) | 58 000 |

| Scope (fold 0 only) | Molecule-oracle pairs | 3 narrators, blind | 3 narrators, both | Opus, blind | Opus, both |
|---|---|---|---|---|---|
| All of fold 0 (102 molecules, both oracles) | 204 | 17 M | 25 M | 8 M | 12 M |
| Fold 0, molecules eligible in both oracles (77, what `select --n 77` takes) | 154 | 13 M | 19 M | 6 M | 9 M |

The 30 molecules of 6 December can be subtracted (60 pairs, already narrated by the three models and judged both ways with Opus). Do not extend track B beyond fold 0.

## 6. Decision rules and the paper

- **Go for the paper** if, with the matrix's own models (track A), the blind-domain Recourse effect under the descriptor oracle is positive with p < 0.05 for at least two of the four Qwen narrators (or pooled over narrators with molecules as the unit), and the contrast with the GCN has a bootstrap interval above 0. Then:
  - `article*/sections/exp_setting.tex`: the second oracle of BBBP (what it reads, its descriptors and coefficients, its accuracy next to the GCN's) and the blind domain condition.
  - `article*/sections/probes.tex`: why the control must not receive the mechanism (otherwise a textbook oracle makes the difference zero by construction).
  - `article*/sections/exp_results.tex`: RQ2 with the two oracles, and the ceiling as the reason Recourse is at the floor under the GCN.
  - Limitations: the descriptor oracle is a domain-aligned oracle, not the world; measuring the distance between oracle and world is task B3 of the PhD.
- **If the effect does not appear with the matrix's judges** but did with Claude's: the judges of the matrix are the limit; report Recourse as conditioned on the oracle (the ceiling result alone supports that) and mention the stronger judge as future work.
- **Either way** Reconstruction (atom-level) and Consistency stay the probes that compare narrators.

## 7. Files

| File | What |
|---|---|
| `src/utils/mol_descriptors.py`, `tests/mol_descriptors_unit.py` | Descriptors from the graph, checked against RDKit |
| `src/oracle/custom/oracle_mol_descriptors.py` | The descriptor oracle |
| `lab/config/narratives/pairs/bbbp/generate_minimize0_desc.jsonc` | Pairs pass with it |
| `src/utils/semantic_features.py`, `scripts/narr_rescore.py`, `tests/narr_rescore_unit.py` | Atom-level Reconstruction |
| `scripts/narr_recourse_ceiling.py` | Recourse without a judge: random and rule-following proposals |
| `src/utils/probe_common.py` (`blind_domain`), `scripts/run_paper_probes.py` (`domain` condition), `src/utils/probe_inputs.py`, `tests/recourse_blind_unit.py` | The blind-domain condition |
| `lab/config/narratives/matrix_local.json` (`gpt-oss-20b-blind`) | The judge that runs it |
| `scripts/narr_subagent_probe.py` | Prompts and scoring for externally answered Recourse (track B) |
| `tools/subagent_probe/` (`write_cases.py`, `narrate.js`, `judge.js`, `collect.py`, `analyze.py`), `.claude/agents/prompt-responder.md` | Track B's tools |
| `docs/narratives/RUNS_GIANRICO.md` | Track A's tutorial |
