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
