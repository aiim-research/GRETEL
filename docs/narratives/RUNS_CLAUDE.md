# Running the Claude cells (Rodrigo's machine, his subscription)

The controls of `PLAN_CROSS_JUDGE.md` that need a Claude model. They run here, not on kalifano: `fleet` never queues a model marked `local`. Everything else of the matrix (Gemma, GPT-OSS, GLM) is in `RUNS_RODRIGO.md` and waits for the cluster.

**The rule that governs all of this:** nothing here may cost the company money on top of the subscription. The calls go through the CLI's stored credentials, never an API key, and a refusal about credit, billing or a usage limit stops the batch instead of being retried. Never set `ANTHROPIC_API_KEY` to push a run through.

**Pace.** The 5-hour window binds before the weekly one, and parallelism concentrates the spend. One batch at a time, 3 or 4 calls at once, and read the real consumption in the Claude app before the next. Every fill is resumable: what is answered stays in the cache, and running the same command again only asks for what is missing. To stop a batch, `pkill -f narr_claude_fill.py` and then kill the `claude -p` processes it left in flight.

Measured on 18 December: 100 Fable judge calls at effort high moved the weekly limit by less than 1 %.

```bash
cd ~/projects/GRETEL && conda activate GRTL-cpu    # any environment with the repo's dependencies
G=~/projects/gretel-data/narratives/gianrico-2026-12-16/lab/output/results
T=$G/narr-matrix/tcr64-20b-h200-longwait
D=$G/narr-local/bbbp-desc
```

Add `--dry-run` to any fill to see the count and the cached share without calling anything. Do that first, every time.

## Control 1. A frontier judge where there is headroom (Fable on Tree-Cycles)

The question cell A left open: Fable has only ever been tested where the control arm was already near its ceiling. Tree-Cycles has headroom (GPT-OSS-20B's control is 0.61 and it gains +0.27 there with the 27B narrator), so this is the clean test.

```bash
# 200 calls, the 27B narrator. Start here.
python scripts/narr_claude_fill.py --run-root $T --judge claude-fable-5-2-judge \
    --from gpt-oss-20b --narrator qwen3.5-27b --jobs 3

python scripts/narr_claude_score.py --run-root $T --judge claude-fable-5-2-judge \
    --narrator qwen3.5-27b --against gpt-oss-20b \
    --output ~/projects/gretel-data/narratives/claude-score/tcr-27b.json
```

Compare the printed `diff` with GPT-OSS-20B's +0.27 and Gemma-4-12B's +0.46 on the same cell. The prediction registered in `PLAN_CROSS_JUDGE.md` section 8 is that Fable gains at least as much as the 20B.

If it gains and you want the narrator-scale axis as well (the four narrators, 445 calls in all, 200 of them already answered by the command above, since the control arm is shared):

```bash
python scripts/narr_claude_fill.py --run-root $T --judge claude-fable-5-2-judge --from gpt-oss-20b --jobs 3
for n in qwen3.5-2b qwen3.5-4b qwen3.5-9b; do
  python scripts/narr_claude_score.py --run-root $T --judge claude-fable-5-2-judge \
      --narrator $n --against gpt-oss-20b
done
```

## Control 2. Cell B: Opus narrating, judged by the open judges

The other end of the cross: whether an Opus narrative carries something the Qwen ones do not, enough for a judge whose control sits at 0.13 to use it. Recourse reads only the `direct` narrative of its arm, so the fill is restricted to that: **102 calls instead of 916**. The first attempt, without the restriction, was stopped on 18 December after burning nearly the whole 5-hour window.

```bash
python scripts/narr_claude_fill.py --run-root $D --generator claude-opus-5-5 \
    --arm minimized --direction direct --jobs 3
```

Opus costs far more per call than Fable, so read the consumption after this one before anything else.

Then the matrix replays the narration from the cache (no calls) and writes Opus in as a narrator of the run:

```bash
python scripts/paper_probe_matrix.py run-chain --role generator --ids claude-opus-5-5 --run-root $D
```

Expect the directions left out (`inverse`, `identity`, `renamed`) to come back as `model_error`. That is by design: it marks the other probes' records of that run and never Recourse's, because the arm's `input_status` stays `success`. Do not run Reconstruction or Consistency on this narrator without filling the whole run first.

The judging costs nothing and runs on the GPU, so it waits for the cluster. On kalifano, once `$D` is there with Opus narrated:

```bash
python scripts/paper_probe_matrix.py fleet --dry-run --max 1 --role judge \
    --id gpt-oss-20b-blind --run-root <the run on the server>
```

The baseline to beat is GPT-OSS-20B with Qwen narratives: 0.13 with the explanation and 0.13 without.

## What is already done and must not be run again

Cell A, 404 calls, all in the cache (`~/projects/gretel-data/narratives/claude-cache`). Its result is section 7 of `PLAN_CROSS_JUDGE.md`. Running its fills again answers nothing and costs nothing: the cache serves them.

| Cell | Calls | Where |
|---|---|---|
| Fable judging the 2B narrator, BBBP (GCN) | 100 | `bbbp`, blind domain |
| Fable judging the 2B narrator, BBBP (descriptors) | 100 | `bbbp-desc`, blind domain |
| Fable judging the 27B narrator, BBBP (descriptors) | 204 | `bbbp-desc`, blind domain |

## If something goes wrong

- **A fill stops with `STOPPED, a call was refused for credit, billing or usage`.** It reached a limit. Nothing was retried and nothing was spent beyond it. Wait for the window and run the same command again.
- **`No cached answer ... and offline is set`** from the score script: that cell is not filled. Run the fill first, or score the narrator that is.
- **The effort of a run cannot be changed.** A run freezes a model's parameters when it is extended, and `extend` refuses a changed parameter under the same id, on purpose, so that two configurations never mix. The runs use effort high, which is what cell A used. A different effort needs a new id in `matrix_local.json`.
