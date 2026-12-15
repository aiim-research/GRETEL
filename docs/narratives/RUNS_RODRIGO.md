# Narrative paper, Rodrigo's account

From 6 November to 14 December every GPU run was in Gianrico's account (`RUNS_GIANRICO.md`), because his quota held the weights and ours (64 GB) did not. This account computed the pairs and runs the CPU work of protocol v2 (`docs/v2/RUNS.md`). Since 14 December the quota here is 512 GB, so this account can hold the weights too and runs class `l` (last section).

**Plan C (16 November).** Everything local, each model with its own GPU budget, in three memory classes (`EXPERIMENTS.md`, section 10). On this side:

- Read what Gianrico sends and answer (the memory numbers of his logs arrived on 17 November): the numbers of the load test (if a budget is short, change `lab/config/narratives/matrix_local.json`, giving a changed model a new id, push, and he runs `extend`), and the output of `extend` on the three runs (his step 3). The Recourse results on Tree-Cycles (his step 4) arrived on 19 November and the go is given (`EXPERIMENTS.md`, section 14).
- Tree-Cycles is his run of 14 November, reused (`EXPERIMENTS.md`, section 12). Its results are analysed in section 11.
- Ask Francesco and Giovanni for a reservation of one H200 for two days. GPT-OSS-120B needs 71 GiB free at once and that has not been seen in a week. With a reservation it judges everything in one job.
- Decide the primary judge when class `l` has either run or waited its 8 days without memory.

**The pairs (done, 5 November).** For each fold-0 instance of a dataset (an input graph), the counterfactuals the narrators will explain, in three arms: the DCE seed, its BLS-F minimization, and a random subset of the seed's edits of the minimized size (the size control). One GRETEL run per dataset (DCE + BLS-F, no LLM, `lab/config/narratives/pairs/<dataset>/`) wrote one JSON per instance under `lab/output/results/narr-<dataset>_dce_lclsf/.../probe_inputs/`, with both graphs of every arm, the oracle's classes, the true typed edit set (the ground truth of the probes), the renaming permutation, the Recourse budget K, and the exact prompts every narrator will receive (direct, inverse, renamed, identity). `prepare` copies them into each run of the matrix with their hashes. They are in `dev`: Tree-Cycles 64 (100 instances), BBBP (102) and AIDS (100), every arm valid. How they were made, to make them again:

```bash
cd ~/projects/GRETEL && launchers/server_sync.sh && conda activate GRTL
launchers/slurm_submit.sh -p normal -m 3 docs/narratives/NARR_B00.md
for d in tcr64 bbbp aids; do echo $d $(find lab/output/results/narr-${d}_dce_lclsf -name 'cf_*.json' | wc -l); done
```

Then, at home: `rsync` of `lab/output/results/narr-*_dce_lclsf`, commit and push to `dev`.

The GPU environment `GRTL-llm` built in this account on 5 November (`scripts/slurm_setup_llm_env.sh`) stays, for small GPU tests; the weights of the paper's models are not downloaded here.

## Class `l` in this account, from 14 December 2026

**Decision of 14 December (Rodrigo): class `l` goes last.** The paper is finished without Gemma and GPT-OSS-120B, Rodrigo shows it to the tutors and asks them whether the second narrator family and the larger judge are needed. Until then this account completes classes `s` and `m` on its copy of the runs and runs the blind budget sweep (step 3b); steps 4 to 6 wait. Without GPT-OSS-120B the paper reads as `EXPERIMENTS.md`, section 10, already says: GPT-OSS-20B is the primary judge, supported by V0 and by its agreement with GLM.

**What the cards are** (checked on 14 December with one-minute jobs from this account). compute-2-3 has three GPUs: `dslow`, `fast` and `mid`, and `mid` is an H200 NVL (143 771 MiB) in MIG mode with one full-size instance. compute-0-3 has eight (`slow` 2, `fast` 4, `mid` 2), and `fast` is an A100 80GB PCIe (81 920 MiB). Slurm gives a job a card but not its memory: the `mid` H200 that Slurm listed as free had 142 825 MiB in use, and the A100 given to a `fast` job already had 35 627 MiB of another process. So waiting for free memory (`slurm_paper_probes.sh`) is needed on every node, and a reservation for class `l` has to be of a whole H200 node with nothing else on it, not just a Slurm allocation. That day the `fast` card of compute-2-3 was allocated to another user's job until 16 December, and one more job of another user (any GPU, 28 days) was queued behind it.

Classes `s` and `m` ran in Gianrico's account. Class `l` (Gemma-4-31B-it, the second narrator family, and GPT-OSS-120B, the primary judge) failed there twice for memory (jobs 546916 and 546918 of 1 December, 548170 and 548174 of 6 December) and now runs here, whole, so that he does not relaunch it a third time. He no longer launches `--tier l` (`RUNS_GIANRICO.md`, step 5), so the two accounts never compete for one card and the GPU lock being per user (`/tmp/gretel-gpu-$(id -un)-<uuid>.lock`) does not matter. The copy of the runs made here becomes the one the paper's tables are made from: nothing goes back to him.

**What limits it** (`EXPERIMENTS.md`, section 16). The neighbour on compute-2-3 leaves 67.7 GiB free at its peak and about 100 GiB in windows of 2 to 10 minutes. GPT-OSS-120B needs 69.7 GiB and about 8 minutes to be up, Gemma 92.6 GiB and about 12. So the judge should get through within a few attempts, and Gemma most likely needs a reservation of the node (ask Francesco and Giovanni in parallel, see Plan C above). Changing the account changes none of these numbers.

**Why two fleets.** In one fleet the evaluators' array waits (`afterany`) for the narrators' array, so the judge would sit behind Gemma for up to `max_wait` (8 days). `fleet --role` (since 14 December) queues one role alone: the judges first, Gemma on its own, and the judges again for Gemma's narratives once it has written them.

**What it computes**, on the four runs (Tree-Cycles `tcr64-20b-h200-longwait`, BBBP, AIDS and BBBP with the descriptor oracle):

1. GPT-OSS-120B and its budget sweep over the narratives of the four Qwen3.5 narrators.
2. Gemma's narratives.
3. Over Gemma's narratives, every judge (GPT-OSS-20B with its sweep and its blind condition, GLM-4.7-Flash, GPT-OSS-120B with its sweep) and Gemma's self-evaluation, which loads Gemma again.

If Gianrico's zip leaves some cell of classes `s` or `m` incomplete, the fleets of steps 4 and 6 complete it here (they queue every judge of the classes up to `l` that has work left).

**Rules.** Only Slurm jobs compute; on the login node only git, `sbatch`, `squeue`, `scancel`, `tar` and the commands below that read JSON (`summary`, `pending`, `extend`, `fleet`). At most 10 jobs of this account at a time: the arrays below run at most 4 tasks together.

**Step 0. Code and checks.** On kalifano:

```bash
cd ~/projects/GRETEL && git rev-parse --abbrev-ref HEAD      # dev
launchers/server_sync.sh && git log --oneline -1     # the commit of 14 December with fleet --role
conda activate GRTL
quota -s                                              # about 200 GiB of weights must fit
```

A GPU on compute-2-3 for this account, and the version of vLLM (Gianrico's runs used 0.33.0, keep the same):

```bash
sbatch -p cuda --gres=gpu:fast:1 --nodelist=compute-2-3 -c 2 --mem=8G -t 00:15:00 -o lab/output/logs/check_gpu_%j.out <<'EOF'
#!/bin/bash
for b in ~/miniforge3 ~/miniconda3 ~/anaconda3; do [ -f $b/etc/profile.d/conda.sh ] && source $b/etc/profile.d/conda.sh && break; done
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
conda activate GRTL-llm
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
EOF
```

Network from a compute node (200 means yes):

```bash
sbatch -p normal -c 1 --mem=1G -t 00:05:00 -o lab/output/logs/check_net_%j.out \
  --wrap "curl -sS -o /dev/null -w 'huggingface %{http_code}\n' https://huggingface.co/api/models/openai/gpt-oss-20b"
```

If vLLM is not 0.33.0: `sbatch -p normal --export=ALL,VLLM_VERSION=0.33.0 scripts/slurm_setup_llm_env.sh` (needs the network on the node). If the node has no network, the weights of step 1 cannot be fetched by a job: ask Gianrico to make his `~/hf_cache/hub/models--*` of the four models readable and copy them with a CPU job (`cp -r` into `~/hf_cache/hub/`).

**Step 1. The weights**, once, on a CPU job (a few hours). The jobs run with `HF_HUB_OFFLINE=1` and `HF_HOME=~/hf_cache`, and the configuration pins each revision, so the download must be those revisions into that cache. No model needs a token: Gemma 4 is Apache 2.0 and not gated (checked on 14 December). GPT-OSS without `original/` and `metal/`, which vLLM does not read (about 65 GiB less).

```bash
sbatch -p normal -c 4 --mem=8G -t 12:00:00 -o lab/output/logs/hf_download_%j.out <<'EOF'
#!/bin/bash
for b in ~/miniforge3 ~/miniconda3 ~/anaconda3; do [ -f $b/etc/profile.d/conda.sh ] && source $b/etc/profile.d/conda.sh && break; done
conda activate GRTL-llm
export HF_HOME=$HOME/hf_cache
python - <<'PY'
from huggingface_hub import snapshot_download
for repo, revision in [('openai/gpt-oss-20b', '6cee5e81ee83917806bbde320786a8fb61efebee'),
                       ('openai/gpt-oss-120b', 'b5c939de8f754692c1647ca79fbf85e8c1e70f8a'),
                       ('zai-org/GLM-4.7-Flash', '7dd20894a642a0aa287e9827cb1a1f7f91386b67'),
                       ('google/gemma-4-31B-it', '842da3794eaa0b77d5f08bae87a17459d91ff475')]:
    print(repo, snapshot_download(repo, revision=revision, ignore_patterns=['original/*', 'metal/*']), flush=True)
PY
du -sh $HOME/hf_cache/hub/models--*
EOF
```

**Step 2. A load test with the small judge**, which checks the environment, the cache and offline loading in minutes (22 GiB, easy to find on the card):

```bash
PAIRS="--source lab/output/results/narr-tcr64_dce_lclsf --source lab/output/results/narr-bbbp_dce_lclsf"
python scripts/paper_probe_matrix.py fit --config lab/config/narratives/matrix_local.json --model gpt-oss-20b --node compute-2-3 $PAIRS
```

Its log ends with `FIT OK gpt-oss-20b: loaded in ... s`. `FIT FAILED` with a missing file means the cache or the revision of step 1 is wrong.

**Step 3. The runs.** Gianrico sends a zip of his four runs as they are (asked on 14 December), and a second one if classes `s` and `m` were still running when he made the first. The descriptor oracle is not in it and need not be: a logistic regression (lbfgs) on the training split of fold 0, with nothing random, which this account trains identically, in seconds, the first time a Recourse replay needs it. From the laptop, `scp narr-runs.zip kalifano:projects/GRETEL/`, then on kalifano:

```bash
cd ~/projects/GRETEL && unzip -l narr-runs.zip | head      # the top folders: narr-local/ and narr-matrix/, as on 6 December
ls -d lab/output/results/narr-local/{aids,bbbp,bbbp-desc} lab/output/results/narr-matrix 2>/dev/null   # nothing yet
cd lab/output/results && unzip -q ~/projects/GRETEL/narr-runs.zip -x '__MACOSX/*' '._*' '*/._*' '*.DS_Store' && cd ~/projects/GRETEL
TCR=lab/output/results/narr-matrix/tcr64-20b-h200-longwait
R=lab/output/results/narr-local
RUNS="--run-root $R/bbbp-desc --run-root $R/bbbp --run-root $TCR --run-root $R/aids"
python scripts/paper_probe_matrix.py extend --config lab/config/narratives/matrix_local.json $RUNS   # added: nothing
for r in $TCR $R/bbbp $R/aids $R/bbbp-desc; do echo "== $r"; python scripts/paper_probe_matrix.py summary --run-root $r; done
```

If the listing starts with `lab/output/results/`, unzip from `~/projects/GRETEL` instead. A zip made on a Mac carries `__MACOSX/` and `._*` metadata files, which look like JSON files to the globs, so they stay out. The order of `$RUNS` is the order in which every model goes through the runs: the two BBBP runs first, because the comparison between the two oracles is the paper's central result and a task that ends early has done them. Each `summary` reads the run's frozen pairs from the copy itself (`frozen_path`), so it also proves that the copy is complete: "Narrators done" has the four Qwen3.5 and "missing" only Gemma.

Whether classes `s` and `m` are finished in this copy (each command prints nothing when they are):

```bash
Q=qwen3.5-2b,qwen3.5-4b,qwen3.5-9b,qwen3.5-27b
python scripts/paper_probe_matrix.py pending --role generator --ids $Q $RUNS
python scripts/paper_probe_matrix.py pending --role self --ids $Q $RUNS
python scripts/paper_probe_matrix.py pending --ready --role judge --ids gpt-oss-20b,gpt-oss-20b-sweep,gpt-oss-20b-blind,glm-4.7-flash $RUNS
```

If they print nothing, go on to step 4. If they list cells and Gianrico's jobs are still running, this copy is not the final one: launch nothing on it, and when the second zip arrives remove the four runs (`rm -r lab/output/results/narr-local/{aids,bbbp,bbbp-desc} lab/output/results/narr-matrix`, nothing of this account is in them yet) and unzip the new one. If his jobs have ended and cells are still listed, they were left incomplete there, and step 4 completes them here.

**Step 3b. Classes `s` and `m` and the blind budget sweep**, on this copy. `extend` (step 3) adds `gpt-oss-20b-sweep-blind`, new on 14 December: the Recourse budget sweep (K of 1, 2, 3, 5 and 8, minimized arm, with control) with the domain text blind, on the two BBBP runs. With the full domain text the gain of the explanation is zero by construction on the descriptor oracle, so a sweep there says nothing, and having both oracles under the same text keeps them comparable. GPT-OSS-20B loads once for its four ids.

```bash
python scripts/paper_probe_matrix.py fleet --dry-run --max 3 --tier m $RUNS     # look first: judges and narrators of s and m with work left
python scripts/paper_probe_matrix.py fleet --max 3 --tier s $RUNS
python scripts/paper_probe_matrix.py fleet --max 3 --tier m $RUNS
```

No `--node`: any `fast` card will do (GPT-OSS-20B needs 22 GiB, GLM-4.7-Flash 64 GiB, which an A100 holds when nobody else is on it). Checked on a copy of Gianrico's BBBP run of 6 December: `extend` adds the blind judges, `summary` reads the frozen pairs from the copy, and `fleet --tier s` queues one task, GPT-OSS-20B for its four ids. In that copy the only cells in error were GPT-OSS-120B's (class `l`).

**Gemma-4-12B-it (14 December), in steps 3b's fleets.** The second narrator family and the second Recourse judge in place of class `l` (`EXPERIMENTS.md`, section 17): `gemma-4-12b-it` narrates (class `m`, 40 GiB), and `gemma-4-12b-it-judge` and `-judge-blind` run Recourse over the Qwen3.5 narratives only (a judge never evaluates its own family, per cell). `extend` adds them and `fleet --tier m` queues them with the rest. Load tests of 14 December, both on an A100: narrator loaded in 875 s, judge in 972 s. Since 15 December both judges run with thinking off: with it, 91 % of the pilot's calls ran out of tokens still thinking (`EXPERIMENTS.md`, section 17).

**The Tree-Cycles pilot.** Before the zip, Gemma ran on a copy of Gianrico's Tree-Cycles run of 6 December (`lab/output/results/narr-pilot/tcr64-20b-h200-longwait`, the same frozen pairs; Tree-Cycles' Qwen3.5 narratives are final since November): the judge over the four Qwen3.5 and the narrator (548574), with `fleet --id`. The first judge array (548573, thinking on) was cancelled on 15 December. Its cells were archived by two `extend`s, one with a configuration without the Gemma judges and one with the current one, and the judge was queued again. The narrator waited four hours for memory because of a bug of `slurm_paper_probes.sh`, fixed on 15 December: the cards are split into MIG instances, and the script read the memory of the node's first card (`nvidia-smi -i 0`), where the judge was running, instead of its own (`EXPERIMENTS.md`, section 17). Its outputs are directories of their own, so once the zip is unpacked and extended (step 3) they move into the final copy without touching anything of Gianrico's:

```bash
P=lab/output/results/narr-pilot/tcr64-20b-h200-longwait
rsync -a $P/generated/gemma-4-12b-it/ $TCR/generated/gemma-4-12b-it/
for d in $P/probes/*/gemma-4-12b-it-judge*; do rsync -a "$d/" "$TCR/${d#$P/}/"; done
python scripts/paper_probe_matrix.py summary --run-root $TCR     # gemma-4-12b-it among the narrators done
```

Then step 3b's fleets judge Gemma's narratives on Tree-Cycles too (GPT-OSS-20B, GLM, the self-evaluation) and do everything else on the other runs.

**Steps 4 to 6 are class `l`: they wait for the tutors (decision above).**

**Step 4. GPT-OSS-120B**, now:

```bash
python scripts/paper_probe_matrix.py fleet --dry-run --max 3 --tier l --role judge --node compute-2-3 $RUNS   # look first
python scripts/paper_probe_matrix.py fleet --max 3 --tier l --role judge --node compute-2-3 $RUNS
```

It queues one array of judges and no narrators: GPT-OSS-120B with its sweep over the four Qwen3.5 on the four runs, and the smaller judges, which end at once ("nothing to do now") while Gemma has not narrated.

**Step 5. Gemma**, right after, on its own:

```bash
python scripts/paper_probe_matrix.py fleet --max 1 --tier l --role generator --node compute-2-3 $RUNS
```

It and the judge wait on the same card, and the per-user lock lets only one of them load at a time, so they never take each other's memory. It waits at most 8 days; launching the same command again later queues it again if it gave up. If it is still waiting after a few days, that is the reservation, not another launch.

**Step 6. The judges over Gemma's narratives**, once `generated/gemma-4-31b-it/generation.json` exists in the four runs:

```bash
python scripts/paper_probe_matrix.py fleet --max 3 --tier l --node compute-2-3 $RUNS
```

No narrators are left, so it queues only the evaluators: the cells of Gemma for every judge, and its self-evaluation (which needs Gemma's 93 GiB again, so it also wants the reservation). Every command can be launched again: it only queues what is missing.

**Watching it.** `squeue -u $USER`; each task writes `lab/output/logs/slurm_<job>.out`. Normal lines: "waiting for N MiB free", "enough free (1 of 3 checks), waiting for it to hold", "starting after N s", and "another job took the memory while the model was loading ... (retry N)". Exit status 3: never enough memory in 8 days. Exit status 5: the model did not fit on an idle card, which means its budget is wrong and is a bug to fix, not to relaunch. Progress: `summary` as in step 3.

**Step 7. The results to the laptop**, when step 3b has ended (and again after step 6, if class `l` runs) (they are data, not code: `~/projects/gretel-data`, see its README):

```bash
rsync -aK kalifano:projects/GRETEL/lab/output/results/narr-local/ ~/projects/gretel-data/narratives/runs/narr-local/
rsync -aK kalifano:projects/GRETEL/lab/output/results/narr-matrix/tcr64-20b-h200-longwait/ ~/projects/gretel-data/narratives/runs/tcr64-20b-h200-longwait/
```
