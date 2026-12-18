# Plan: the cross design of Recourse (narrator and judge separated), 18 December 2026

**This file registers the hypothesis and the decision rules before the first call of the design. It is committed before any answer exists, so that what it predicts can be read against what came out.** The idea was born looking at the data of 17 December, which is why it is written down first: a design read off its own results proves nothing.

## 1. Why

Recourse works on Tree-Cycles and is at the floor on molecules. Two separate things cause the floor, and the runs so far cannot tell them apart.

- **The oracle.** BBBP's GCN has no transferable mechanism: the ceiling without judges is 0.07 for following the rule against 0.07 for editing at random. There is nothing to measure there, and that is a fact about the oracle, not about the probe. The descriptor oracle does have one: 0.32 against 0.08.
- **The reader.** With the descriptor oracle there is room, and nobody in the matrix uses it: GPT-OSS-20B reaches 0.12 to 0.16 with the explanation, far below its 0.32 ceiling, and its gain is not separable from zero in any cell.

The internal control of 8 December did find the effect (track B of `PLAN_RECOURSE_ORACLE.md`): with the blind domain text and the descriptor oracle, Opus narrating and Fable judging gave 0.62 against 0.38 (p 0.0015), while Haiku (+0.06) and Sonnet (+0.12) gave nothing. In that control the judge was fixed and the narrator varied, so it shows that a strong **narrator** is needed. It does not show that a strong judge is needed, and it cannot enter the paper: Opus and Fable are one family, which the paper's own per-cell rule forbids.

## 2. The design

BBBP, both oracles (GCN and descriptors), blind domain text, minimized arm, the condition `ctx-off_mode-dict_k-record_domain-blind` that the runs already use.

| | Open judge (GPT-OSS-20B, Gemma-4-12B) | Claude judge (Fable) |
|---|---|---|
| **Open narrator** (Qwen3.5 2B to 27B, Gemma-4-12B) | done: no effect | **cell A** |
| **Claude narrator** (Opus) | **cell B** | same family: never in the paper |

Cells A and B keep the per-cell family rule, so both can be reported. Cell A reuses the narratives that exist, so only the judge is new.

## 3. What each outcome would mean

Written before seeing any answer.

- **A works and B does not.** The reader is the bottleneck. A good explanation is already there in the Qwen narratives, and only a strong enough judge turns it into an action. Recourse then measures the pair (explanation, reader), and the paper says so.
- **B works and A does not.** The explanation is the bottleneck. The open narrators do not say what the oracle uses, and any judge fails on them.
- **Both work.** Both ends have to be good enough, which is the reading the control already suggests.
- **Neither works.** The effect of the control came from Opus and Fable sharing a family, and the paper reports Recourse as conditioned on the oracle, with the control described as an internal probe and no cell of its own.

**The prediction, for the record:** A gives a gain of the order of +0.10 to +0.25 under the descriptor oracle and nothing under the GCN, and B gives less than A. It rests on the ceiling (the room exists and the 20B does not use it) and on the control (Fable did use it).

**What would also be worth knowing:** whether GPT-OSS-120B, if the tutors approve class `l`, replicates cell A. A reviewer will ask whether the probe needs a proprietary model, and an open replication answers it.

## 4. How it is run

The matrix treats Claude as one more model (`src/LLMexplaneability/claude_cli.py`, entries `claude-opus-5-5` and `claude-fable-5-2-judge-blind` of `matrix_local.json`), so a Claude cell differs from a local one only in the model:

- The probes send it the same (system, prompt) pairs, from the frozen prompts of the run.
- Each call is one `claude -p` in an empty temporary directory outside any repository, with the probe's system prompt, no tools, no user, project or local settings, no MCP servers and no saved session. Checked on 17 December: the model sees no user instruction, no memory and no file of the project, only a fixed preamble of about 900 tokens that the CLI adds about its environment.
- Answers are cached on disk by (model, effort, system, prompt, seed), so a rerun makes no call and the tables can be regenerated offline.
- The records are the matrix's own, so `narr_paper_numbers.py` counts these cells like the rest.
- Checked end to end on 17 December: the answers of GPT-OSS-20B served through this path reproduce its Recourse records exactly, 612 of 612 in `bbbp` and `bbbp-desc`, same status and same outcome. The path changes nothing.

**Effort medium** (decided on 18 December, for cost).

**No cost to the company (hard rule, Rodrigo, 18 December).** The calls go through the CLI's stored subscription credentials: checked that `ANTHROPIC_API_KEY` is not set and no settings file defines `apiKeyHelper`, and the CLI reports `extra_usage_disabled`, so reaching the plan's limit fails the call instead of billing extra. `ANTHROPIC_API_KEY` is never set to make a run go through. A refusal about credit, billing or a usage limit raises `BillingStop`, which is never retried and stops the whole batch, leaving what was answered in the cache. **Sampling cannot be set through the CLI: no temperature, no top_p, no seed.** The paper must say it: the Claude cells are not reproducible the way the local ones are, and what makes them auditable is the cache of the exact answers, not a seed.

## 5. Cost and the pilot

Measured on 17 December with 3 real calls per model, effort high, at the CLI's list prices (a subscription does not pay that: its limit is usage, not an amount; the figures compare cells):

| Cell | Calls | List price |
|---|---|---|
| A, Fable over the four Qwen, both oracles | 895 | about 218 USD |
| B, Opus narrating, both oracles | 1724 | about 336 USD |

Prompts are large (about 14 000 tokens for narration, 8 800 for judging), which is where the cost is.

**Pilot of 100 calls of cell A, 18 December**, before committing to the rest: it measures the real consumption against Rodrigo's subscription, the share of answers the probe can read, and the time per call. The limit is applied with `--limit`, which keeps the first prompts in the order of narrators and sources, so the pilot covers whole instances of the first narrator rather than a sample spread over all of them. Its numbers decide whether A runs whole, and only then whether B runs at all.

## 6. Where things are

- Backend: `src/LLMexplaneability/claude_cli.py`. Tests: `tests/claude_cli_unit.py`.
- Parallel fill of a run's prompts: `scripts/narr_claude_fill.py`.
- Cache: `~/projects/gretel-data/narratives/claude-cache` (outside the repository, like the rest of the data).
- Runs: `narr-local/bbbp` and `narr-local/bbbp-desc` of Gianrico's batch of 16 December, extended on 17 December with these two entries.
- `fleet` never queues a model marked `local`: Claude runs on the machine that has the CLI, with `run-chain`.

## 7. Result of cell A, 18 December 2026

Three fills of `claude-fable-5-2-judge-blind`, effort high (the runs' configurations were frozen with it before the change to medium, and the script reports the effort it uses), blind domain, minimized arm, over the narratives that already existed. 404 calls, none failed, **404 of 404 answers readable by the probe** (GPT-OSS-20B leaves about 4 % unreadable, Gemma-4-12B about 9 %), 4 reuses of the forbidden original edit set in 202 judged molecules.

| Oracle | Judge | Narrator | n | With | Without | Gain | p |
|---|---|---|---|---|---|---|---|
| GCN | Fable | 2B | 50 | 0.16 | 0.10 | +0.06 | 0.45 |
| GCN | GPT-OSS-20B | 2B | 50 | 0.08 | 0.08 | +0.00 | 1.00 |
| Descriptors | Fable | 2B | 50 | 0.48 | 0.44 | +0.04 | 0.82 |
| Descriptors | GPT-OSS-20B | 2B | 50 | 0.14 | 0.10 | +0.04 | 0.73 |
| **Descriptors** | **Fable** | **27B** | **102** | **0.46** | **0.47** | **-0.01** | **1.00** |
| Descriptors | GPT-OSS-20B | 27B | 102 | 0.13 | 0.13 | +0.00 | 1.00 |

**The prediction of section 3 is refuted.** It said cell A would give +0.10 to +0.25 under the descriptor oracle. With the best narrator and 102 molecules it gives -0.01, with 17 molecules won against 18 lost, so this is not low power: the effect is absent.

**What the cell did find, and it is the result worth reporting.** The strong judge is a far better actor: it reaches 0.46 against the 20B's 0.13 on the same molecules, and 0.44 to 0.47 **without any explanation**, above the 0.32 the ceiling script estimated for following the oracle's rule. The descriptor oracle decides with TPSA, donors, acceptors, size and halogens, which are the textbook rules of blood-brain barrier penetration, so a frontier model reconstructs the mechanism by itself even when the domain text is blind. The control arm stops being a control: the reader already holds what the explanation would tell it.

The control arm does not depend on the narrator (its prompt carries no narrative), which the fills showed directly: the 27B fill found 50 of its prompts already cached from the 2B fill. So the comparison is of one number against a fixed baseline of 0.47, and the explanation does not beat it with either narrator (0.44 with 27B, 0.48 with 2B on the same 50 molecules).

Conditionally the explanation is not inert: where the control fails it rescues 31 % of the molecules under the descriptor oracle (17 of 54) against 11 % under the GCN. It also loses about as many as it wins (17 against 18), so the net is zero. It moves the judge, it does not improve it.

**The condition of validity this adds to the paper.** Recourse needs a reader able to act but that does not already know the mechanism. With an oracle whose rule is common domain knowledge, a frontier reader solves the control on its own and the probe has no room left. Tree-Cycles' rule is arbitrary and synthetic, no such shortcut exists, and the probe measures there. This is a condition anyone using the probe has to check, not a defect of this run.

It also gives the likeliest reading of track B's +0.24: there the narrator was Opus, of the judge's own family, which is why that control can never be a cell of the paper.

**What is left of the cross design: cell B.** The reader is not the bottleneck under the descriptor oracle, because a strong reader needs no help. The remaining question is the other end: whether an Opus narrative carries something the Qwen ones do not, enough for the open judges (whose control sits at 0.13) to use. That is the only cell of the design that can still turn Recourse into a positive result, and its control arm is already measured.

## 8. The controls still missing, registered on 18 December 2026

Cell A answered the question it was asked and raised a sharper one, which Rodrigo put plainly: if Recourse needs a structural oracle, a good enough narrator and a judge that is not too good, it measures in a band too narrow to be of use to anybody. Two of those three do not survive the data.

- **"A good enough narrator" is not supported.** On Tree-Cycles the 2B narrator, the weakest, gives +0.12 with p 0.017 under GPT-OSS-20B and +0.26 under Gemma-4-12B. Where there is headroom, a weak narrator shows the effect. The condition came from reading track B, and the matrix contradicts it.
- **"A structural oracle" is not a restriction on the probe, it is what the probe reports about the oracle.** The ceiling script measures it without any judge, and an oracle with no transferable mechanism is a finding about that model: no explanation of its decisions can be acted on.
- **What is left is not "a judge that is not too good", it is that the control arm has headroom**, and it is measured by running the control alone, before anything else. Tree-Cycles makes the distinction clear: its mechanism is stated in the domain text, so the reader knows the rule, and the control still sits at 0.44 against 0.56 with the explanation, because knowing the rule is not executing it. Under the descriptor oracle Fable both knows the rule and executes it, and the control reaches 0.47.

So the probe measures the **marginal utility of an explanation to a given reader**, and marginal utility is reader-relative by definition. Zero gain for a reader that already knows the mechanism is the correct answer, not a failure of the metric. The gap in the data is that a frontier reader has only ever been tested where there was no headroom.

### Control 1: a frontier judge where there is headroom (Fable on Tree-Cycles)

`claude-fable-5-2-judge` over the Tree-Cycles narratives, condition `ctx-off_mode-dict_k-record`, minimized arm, full domain, which is the condition that gives +0.27 for GPT-OSS-20B and +0.46 for Gemma-4-12B with the 27B narrator. 200 calls for the 27B narrator alone, 445 for the four.

**Prediction, registered before the calls:** Fable gains on Tree-Cycles, by at least as much as GPT-OSS-20B's +0.27, with a control arm clearly below 1 (the 20B's is 0.61). Both outcomes are informative and both are reported:

- **It gains.** The probe works with a frontier reader, the objection that it only works with weak judges falls, and the single condition of validity is the headroom of the control, measured before the probe like the baseline of any controlled experiment.
- **It does not gain.** Then the limitation is the frontier reader itself and not the domain, Rodrigo's worry is right, and the paper reports it as a known limit with the measurement behind it.

### Control 2: cell B made affordable (Opus narrating, open judges)

Recourse reads only the `direct` narrative of its arm, so a Recourse-only narrator fill is `--arm minimized --direction direct`: **102 calls instead of 916** in `bbbp-desc`, which is what made the first attempt unaffordable (it was stopped on 18 December after about 10 % of the week and nearly the whole 5-hour window). The directions left out come back as `model_error` and mark only the other probes' records of that run, never Recourse's: the arm's `input_status` stays `success`, which is what the probe reads. The narration runs here, the judging runs on the GPU and costs nothing, so cell B is now two cheap steps instead of one expensive one.

**Prediction, registered before the calls:** GPT-OSS-20B, whose control sits at 0.13 with plenty of headroom, gains with Opus narratives where it gained nothing with Qwen ones. If it does, explanation quality is the bottleneck for a weak reader and Recourse is a positive result on molecules; if it does not, the oracle's ceiling is the whole story and the paper says so.

### Pace

The binding limit is the 5-hour window, not the weekly one, and Opus costs far more per call than Fable (see the memory note of 18 December). Each batch goes with 3 or 4 calls at once, one batch at a time, and Rodrigo reads the real consumption before the next. `scripts/narr_claude_fill.py` is resumable: what is answered stays in the cache and a second run only asks for what is missing.
