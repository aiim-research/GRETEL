# Narrative paper, the model matrix on shared GPUs (Gianrico's account)

Updated 6 December 2026, after your batch of classes `s` and `m`. Overview: `RUNS.md`. Why and what it means for the paper: `EXPERIMENTS.md`, sections 10 to 15 (section 15 is the new one).

## The batch of 6 December: Recourse with a second oracle

**Why.** Your batch showed that Recourse on BBBP and AIDS sits at the floor (0.01 to 0.08 in both arms) while it works on Tree-Cycles. A diagnostic without any judge says why: the GCN of BBBP changes class with edits that only work in their exact place, so no explanation can be transferred to another part of the molecule. We trained a second oracle for BBBP that decides through chemistry (a logistic regression on polar surface area, hydrogen-bond donors and acceptors, size and lipophilic atoms, computed from the same graph the GCN reads; accuracy 0.84 against the GCN's 0.89). With it the target becomes reachable by following the explanation, and a check with Claude models as narrators and judge (30 molecules) found the effect we are after once the judge's domain text no longer states the mechanism: with the explanation 0.57, without it 0.30 on the new oracle, and nothing on the GCN. This batch measures that with the matrix's own models: the same 102 BBBP molecules, narrated and judged by the same models, under two oracles.

**What is new in the code.**

| What | Where |
|---|---|
| The descriptor oracle | `src/oracle/custom/oracle_mol_descriptors.py`, `src/utils/mol_descriptors.py` |
| The pairs pass with it (DCE and BLS-F as for the GCN) | `lab/config/narratives/pairs/bbbp/generate_minimize0_desc.jsonc`, scope `narr-bbbp-desc_dce_lclsf` |
| A Recourse condition with the domain text "blind" (without the mechanism) in both arms | `"domain": "blind"` in a Recourse condition |
| A judge that runs only that condition, on the BBBP pairs of both oracles | `gpt-oss-20b-blind` in `matrix_local.json` (same model as `gpt-oss-20b`, so it is loaded once with it) |

Nothing that is done changes: the tags of the existing conditions are the same, and the new judge only adds cells.

**Step 1. Update the code** (your class `l` jobs can keep running: they read the code they started with).

```bash
cd ~/GRETEL && conda activate GRTL
git fetch origin && git checkout -f -B dev origin/dev
git log --oneline -1                             # a commit of 6 December
TCR=lab/output/results/narr-matrix/tcr64-20b-h200-longwait
R=lab/output/results/narr-local
RUNS="--run-root $TCR --run-root $R/bbbp --run-root $R/aids --run-root $R/bbbp-desc"
```

`$RUNS` now has a fourth run, `bbbp-desc`, which step 3 creates. Until then, use it without the last `--run-root`.

**Step 2. The pairs of the new oracle** (one CPU job, a few minutes; the oracle trains itself in seconds the first time):

```bash
sbatch -p normal -c 4 --wrap "bash -lc 'conda activate GRTL && python future_main.py lab/config/narratives/pairs/bbbp/generate_minimize0_desc.jsonc 1'"
ls lab/output/results/narr-bbbp-desc_dce_lclsf/*/*/*/probe_inputs/*/run_1/fold_0/ | wc -l     # 102 when it ends
```

**Step 3. Prepare the new run and bring the others to the configuration** (CPU, minutes):

```bash
sbatch -p normal scripts/slurm_matrix_prepare.sh lab/config/narratives/matrix_local.json $R/bbbp-desc lab/output/results/narr-bbbp-desc_dce_lclsf
tail -n1 lab/output/logs/matrix_prepare_*.out | tail -n1                     # Matrix: .../narr-local/bbbp-desc
python3 -c "import json; print(json.load(open('$R/bbbp-desc/matrix.json'))['content_fingerprint'][:12])"
python scripts/paper_probe_matrix.py extend --config lab/config/narratives/matrix_local.json $RUNS
python scripts/paper_probe_matrix.py summary --run-root $R/bbbp
```

The fingerprint was `f99ea5c8fddd` on Rodrigo's machine. If yours differs, nothing is wrong (the pairs came out slightly different on the server); just tell him. `extend` should print `added: ['judge:gpt-oss-20b-blind']` for each of the three old runs, and the BBBP summary should list five new pending cells (`gpt-oss-20b-blind` for the four Qwen narrators and Gemma). On Tree-Cycles and AIDS the new judge has no pairs to read (its `source_filter` is BBBP only), so its cells there finish empty at once.

**Step 4. Classes `s` and `m`, as before, now over the four runs.**

```bash
python scripts/paper_probe_matrix.py fleet --max 3 --tier s $RUNS
python scripts/paper_probe_matrix.py fleet --max 2 --tier m --node compute-2-3 $RUNS
```

The first narrates `bbbp-desc` with Qwen3.5 2B, 4B and 9B, then GPT-OSS-20B judges it with one load: all probes on `bbbp-desc`, plus the blind Recourse on both BBBP runs. The second narrates `bbbp-desc` with Qwen3.5-27B, then GLM-4.7-Flash judges it, and the narrators judge themselves where the configuration asks. Everything already done on the other runs is skipped. The cells that matter most, if something has to wait: the narrators of `bbbp-desc` and `gpt-oss-20b` and `gpt-oss-20b-blind` on `bbbp` and `bbbp-desc`.

**Step 5. Class `l`**, whenever you relaunch it, with the four runs, so Gemma and GPT-OSS-120B cover `bbbp-desc` too:

```bash
python scripts/paper_probe_matrix.py fleet --max 3 --tier l --node compute-2-3 $RUNS
```

Since 9 December the task no longer gives up when the memory disappears mid-load: it recognizes the three messages vLLM uses for that (the startup check, the KV cache sizing and a CUDA out-of-memory), and it only starts after three consecutive minutes with enough free memory, so a two-minute trough no longer starts a ten-minute load (`EXPERIMENTS.md`, section 16). Two things to expect from your logs:

- Lines like "enough free (1 of 3 checks), waiting for it to hold" are normal: the task saw the memory and is making sure it stays.
- A task that ends with exit status 5 says the model did not fit on a card that was idle, which means its budget is wrong and not that another job took the memory. Send that one to Rodrigo, it is a real bug.

Your logs also set the expectations. The neighbour on compute-2-3 leaves about 67.7 GiB free at its peak and about 100 GiB in windows of 2 to 10 minutes every half hour. GPT-OSS-120B needs about 8 minutes to be up, so it should get through within a few attempts now. Gemma needs about 12 and its 92.6 GiB never fit at the peak, so it will probably keep waiting however many times it is launched. If it is still waiting after a few days, the answer is not another retry: ask the admins for a reservation of the H200 node, or tell Rodrigo so he decides whether the paper goes ahead with Qwen3.5 as the only narrator family.

For the record, this is the diagnosis of the logs you sent on 9 December (jobs 548170 and 548174, and 546916 and 546918 of 1 December): the retry of 19 November only matched the startup message, so a task that lost the memory later in the load ended without waiting again.

**Step 6. What to send Rodrigo**: the output of step 3, then, when the jobs of step 4 end, the results as last time (a tarball of `$R/bbbp`, `$R/bbbp-desc` and whatever else changed, or the branch and pull request of step 8 below).

## Reference: the steps of 19 November

**Where we are.** Your run `narr-matrix/tcr64-20b-h200-longwait` is kept and completed, not repeated: the narratives of Qwen3.5 2B, 4B, 9B and 27B and their Reconstruction and Consistency results (GPT-OSS-20B, GLM-4.7-Flash, self-evaluation) are final. What is left:

| What | Why |
|---|---|
| Recourse on Tree-Cycles with GLM-4.7-Flash | GPT-OSS-20B already did it (18 November, step 4). GLM comes with class `m` |
| Gemma-4-31B-it on the three datasets, in bf16 | It needs 91 GiB: 58 of weights and 29 of KV cache for one 40 960-token prompt, and your jobs gave it 84 |
| BBBP and AIDS, everything | Nothing ran there yet |
| GPT-OSS-120B on the three datasets | Whenever a GPU has 71 GiB free |

**How it runs now.** Each model waits only for its own memory, and the models are queued in three memory classes:

| Class | Models | GiB each | GPUs |
|---|---|---|---|
| `s` | narrators Qwen3.5 2B, 4B, 9B, judge GPT-OSS-20B | 12, 18, 28, 22 | any |
| `m` | narrator Qwen3.5-27B, judge GLM-4.7-Flash | 60, 64 | any, in practice an H200 |
| `l` | narrator Gemma-4-31B-it, judge GPT-OSS-120B | 93, 70 | H200 only |

Every model runs as in your run: bf16, and GPT-OSS as stored. The budgets come from your logs (weights, plus the KV cache of one prompt of the maximum length, plus what vLLM needs besides).

A task is one model over the three datasets (Tree-Cycles, BBBP, AIDS), loaded once. Every command can be launched again: it only does what is missing, so Tree-Cycles' finished narrators and cells are skipped. Rule of the server: only Slurm jobs compute. The commands below only use git, `sbatch`, `squeue`, or read JSON. In every new shell:

```bash
cd ~/GRETEL && conda activate GRTL
TCR=lab/output/results/narr-matrix/tcr64-20b-h200-longwait
R=lab/output/results/narr-local
RUNS="--run-root $TCR --run-root $R/bbbp --run-root $R/aids"
PAIRS="--source lab/output/results/narr-tcr64_dce_lclsf --source lab/output/results/narr-bbbp_dce_lclsf --source lab/output/results/narr-aids_dce_lclsf"
```

Do not move or rename `$TCR`: its manifest records the absolute paths of its frozen pairs.

**Step 1. Update the code.** The memory numbers of your logs are in (thank you): they set the budgets above. Your clone has your own changes of 14 November (a local commit and maybe edits): they are kept on a branch and in a stash, and `dev` is moved to the published one. Results and other untracked files stay where they are.

```bash
squeue -u $USER                                  # should be empty: everything of 14 November has ended
git fetch origin
git branch keep-14-november                      # your current state, local commit included
git status --short | grep -v '^??'               # if this lists files: git stash push -m "edits of 14 November"
git checkout -f -B dev origin/dev
git log --oneline -1                             # the latest commit of dev
```

You did this on the 17th, but before the last change of that evening: your run still lists Gemma in FP8 (`gemma-4-31b-it-fp8`) and GLM with 70 GiB. Run only this again:

```bash
git fetch origin && git checkout -f -B dev origin/dev
git log --oneline -1                             # a commit of 19 November
```

Since the 19th a task that loses its memory to another user while its model loads (vLLM says "is less than desired GPU memory utilization", as GLM's test did on the 18th) goes back to waiting by itself, up to 50 times. Its log says "waiting for it again".

If you never warmed the AIDS raw data (the Recourse probe rebuilds the molecules for the oracle), do it once:

```bash
sbatch -p normal --wrap "bash -lc 'conda activate GRTL && python tools/warm_dataset.py lab/config/narratives/pairs/aids/generate_minimize0.jsonc'"
```

**Step 2. Load test** (`fit`). Each model of classes `s` and `m` is loaded on the real GPU exactly as the matrix will load it, with its budget, and answers the longest prompt of the pairs. A budget that is too tight shows here and costs minutes. One job per model, each waiting for its own memory (class `l` is not tested: its test would wait as long as its real job). GPT-OSS-20B passed on the 18th, and the FP8 test of Gemma is gone, so what is left is the three small Qwen models and class `m`:

```bash
python scripts/paper_probe_matrix.py fit --max 3 --model qwen3.5-2b --model qwen3.5-4b --model qwen3.5-9b --config lab/config/narratives/matrix_local.json $PAIRS
python scripts/paper_probe_matrix.py fit --max 2 --tier m --node compute-2-3 --config lab/config/narratives/matrix_local.json $PAIRS
squeue -u $USER -o "%.16i %.14j %.9T %.11M %R"
```

Results, when they end:

```bash
grep -H '"status"\|"error"\|"load_seconds"' lab/output/results/narr-local/fit/*.json | grep -v config.json
grep -l "FIT" lab/output/logs/slurm_*.out | xargs grep -h "FIT \|Model loading took\|Available KV cache memory\|Maximum concurrency"
```

Send Rodrigo the second output. What to do with each result:

- `FIT OK` for a model: its class can go (steps 4 to 6). Do not wait for the others.
- `FIT FAILED` with "is less than desired GPU memory utilization": the memory was taken 50 times in a row while loading. Run that test again (`fit --model <id>` with the same other arguments).
- `FIT FAILED` with "No available memory for the cache blocks", or "KV cache is needed, which is larger than the available KV cache memory": the budget is short. Run it again with more, e.g. `--memory qwen3.5-27b=66`, and tell Rodrigo the value that passes.
- `FIT FAILED` with anything else: send Rodrigo the last 30 lines of that job's log.
- A test still waiting after two days: tell Rodrigo, with the "MiB free" lines of its log.

**Step 3. Prepare the runs** (CPU jobs, minutes). BBBP and AIDS get new runs, with the frozen pairs and their hashes. If you already prepared them with the code of the 17th, do not prepare them again: the `extend` below brings them to the new configuration.

```bash
for d in bbbp aids; do
  sbatch -p normal scripts/slurm_matrix_prepare.sh lab/config/narratives/matrix_local.json $R/$d lab/output/results/narr-${d}_dce_lclsf
done
tail -qn1 lab/output/logs/matrix_prepare_*.out      # Matrix: .../narr-local/<run>, twice
```

Your Tree-Cycles run was brought to the configuration of the 17th on the 18th (`extend` and `reset`). Do not run `reset` again: it would move GPT-OSS-20B's new Recourse results to the archive. Only `extend`, on the three runs, which puts Gemma back in bf16 (the FP8 entry produced nothing, so it goes to the archive) and sets the new budgets:

```bash
python scripts/paper_probe_matrix.py extend --config lab/config/narratives/matrix_local.json $RUNS
python scripts/paper_probe_matrix.py summary --run-root $TCR
```

For Tree-Cycles the first command should print `added: ['generator:gemma-4-31b-it'] | removed (nothing produced, moved to archive/): ['generator:gemma-4-31b-it-fp8']`, and the second four narrators done, `gemma-4-31b-it` missing and `{'complete': 12, 'error': 0, 'pending': 18}`. The twelve complete cells are the self-evaluations and GPT-OSS-20B's eight. The eighteen pending: GLM's Recourse for the four Qwen narrators, GPT-OSS-120B (and its sweep) for them, and Gemma's six cells.

**Step 4. Recourse on Tree-Cycles: the sanity check. Done on 18 November** (24 conditions, no `oracle_error`, 9 h; the results are in `EXPERIMENTS.md`, section 14). For the record, it was: GPT-OSS-20B judges Recourse for the four narrators and the budget sweep with one load:

```bash
python scripts/paper_probe_matrix.py fleet --max 3 --tier s --run-root $TCR
```

Only one task is queued (`pm-eva-s`), since the narrators are done. When it ends:

```bash
python scripts/paper_probe_matrix.py summary --run-root $TCR
grep recourse $TCR/matrix-summary.csv | cut -d, -f1-6
sacct -u $USER -S 2026-11-17 --format=JobID%18,JobName%12,State,Elapsed | grep "pm-"
```


**Step 5. Class `s` on the three datasets, and class `m`.** Rodrigo's go is given (19 November). Class `s` after its three load tests passed, class `m` after its two:

```bash
python scripts/paper_probe_matrix.py fleet --max 3 --tier s $RUNS
python scripts/paper_probe_matrix.py fleet --max 2 --tier m $RUNS
```

The first narrates BBBP and AIDS with the three small Qwen models and judges them with GPT-OSS-20B. The second narrates BBBP and AIDS with Qwen3.5-27B (Tree-Cycles is done), then GPT-OSS-20B judges it, it judges itself, and GLM-4.7-Flash judges everything it has not judged (Recourse on Tree-Cycles, and BBBP and AIDS). A task waits until its GPU has its budget free, for up to 8 days, and its job can last 10 days. The models of class `m` need 61 and 65 GiB free, which an 80 GB card only has when nobody else uses it, so add `--node compute-2-3` (or another H200 node) to the class `m` command. Without it Slurm chooses, and the task waits on the GPU it got.

**Step 6. Class `l`.** Launch it when the narrators' arrays of step 5 (`pm-gen-s`, `pm-gen-m`) have ended, always on an H200 node:

```bash
python scripts/paper_probe_matrix.py fleet --max 3 --tier l --node compute-2-3 $RUNS
```

Gemma narrates the three datasets when its GPU has 94 GiB free (your jobs found 90 GiB twice on the 16th). Then GPT-OSS-20B, GLM-4.7-Flash and Gemma itself judge its narratives, and GPT-OSS-120B judges everything with one load, when it finds 71 GiB. The same command also queues GPT-OSS-20B and GLM-4.7-Flash again for whatever is still missing, so it doubles as the final sweep. Two things that help:

- It is safe to launch it once per H200 node (`--node <node>`, one command per node): the first task that finds the memory takes the work, one that starts later shares the cells that are left, and none repeats a cell.
- Gemma's narratives are needed before its cells can be judged, but GPT-OSS-120B does not wait for them: it judges the four Qwen narrators at once, and the same command launched later judges Gemma.

If Gemma has not found 94 GiB after a week, tell Rodrigo: the fallback is a lower precision for its KV cache, which halves its 29 GiB.

**Step 7. When something fails, or something changes.** Launching a class again is always the same `fleet` command, once the previous jobs of that class have ended (`squeue` shows no `pm-gen-<class>` nor `pm-eva-<class>`). It queues only the models with work left.

| Symptom | Meaning | What to do |
|---|---|---|
| A task ends with exit status 3, its log says "never ... MiB free" | The memory never appeared in 8 days | Launch the class again, and tell Rodrigo |
| A task ends at once with exit status 4, its log says "queue it on an H200 node" | It got an 80 GB card and its model needs more | Launch the class again with `--node <H200 node>` |
| Log: "is less than desired GPU memory utilization", then "waiting for it again" | Another user took the memory while the model was loading | Nothing: the task waits again by itself. If it ends with that error (50 times in a row), launch the class again |
| Log: "No available memory for the cache blocks" | The model's budget is short | Launch again with `--memory <id>=<GiB>`, and tell Rodrigo |
| `summary` shows `error` cells | Read `<run>/probes/<narrator>/<judge>/error.json` | Launch the class again: it retries them. If it repeats, send the file |
| A job hits the 10-day limit | The cells already complete are kept, the one in progress starts again | Launch the class again |
| Log: "nothing to do now" and the task ends at once | Its narrators have not finished yet, or everything is done | Nothing. A later launch picks it up |

If Rodrigo pushes a changed configuration, bring the runs to it. Nothing that is frozen or done changes:

```bash
git fetch origin && git checkout -f -B dev origin/dev
python scripts/paper_probe_matrix.py extend --config lab/config/narratives/matrix_local.json $RUNS
```

**Step 8. The results to `dev`**, after step 4 and then whenever a class ends:

```bash
git switch -c narr-results                       # the first time; then git switch narr-results && git merge dev
git add $TCR $R && git commit -m "Narrative paper: local matrix, <what ended>"
git push fork narr-results
git switch dev
```

Then open (or update) a pull request from `GianFor:narr-results` into `aiim-research:dev`.

**What to send Rodrigo, in order:** the numbers of the load tests (step 2), the output of `extend` and `summary` (step 3), and anything that says FAILED or error.
