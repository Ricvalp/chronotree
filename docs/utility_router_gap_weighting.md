# Capped-gap TREE preference ablation

This is one user-authorized follow-up to the completed 20k preference comparison.
It tests whether emphasizing consequential within-context choices helps the
router. It does not filter to positive gains, introduce more labels, train the
student, or change the deployed memory controller. It is a TREE-only fitting
ablation against TREE preference, not a matched TREE-versus-FLAT claim.

The baseline is `utility_router_std95k_preferences_20k/tree_preference`.
The launcher verifies its completed checkpoint and offline evaluation under
its original exported runtime, then pins those artifacts. The new job starts
from the same random initialization, not the baseline's trained weights.
Steps, batch size, seed, optimizer, sampled candidate pairs, label inventory,
fitting/development episodes, frozen S_STD95k policy, observations and candidate
features are inherited and cannot be changed through this launcher's CLI.

## Loss and information boundary

Let `g_a` and `g_b` be the original four-draw **discovery** completed-packet gains
of two candidates in the same context. The existing numerical tie margin stays
at `1e-4` for this baseline. For informative pairs:

```text
gap = abs(g_a - g_b)
q = 75th percentile of informative pair gaps in fitting contexts only
w = clip(gap / q, 0.25, 4.0)
pair_loss = softplus(-sign(g_a - g_b) * (score_a - score_b))
batch_loss = sum(w * pair_loss) / sum(w)
```

Calibration enumerates distinct candidate pairs inside each eligible fitting
context. It does not compare candidates across contexts. All such pairs count
equally when computing this quantile; sampling itself remains uniform over
contexts, then uniform over two distinct candidates. A context with more
candidates therefore contributes more calibration pairs, without receiving more
sampling probability. The cap bounds individual raw weights; effective relative
weights also depend on the sampled batch. This is a fixed exploratory rule, not
a statistical confidence weight or a task-success threshold.

Helpful, harmful and ordinary small-gap comparisons remain included. Numerical
ties still have zero preference gradient. An all-tie batch skips its optimizer
update exactly as before. If the entire fitting set has no informative pairs,
the recorded scale falls back to one and no preference update is performed.
The selected quantile and clipping limits are fixed, not a hyperparameter sweep.

Neither development nor independent confirmation measurements determine the
scale, weights, pair sampling or gradients. The full evaluation distribution
stays unweighted, including singleton, near-tied and harmful cases. The report
pairs the weighted and baseline routers on the same development contexts and
computes episode-within-task intervals. Those are offline expert-FM gains, not
closed-loop success or training-seed replication. The held-out panel has already
been inspected during development; this is an exploratory diagnostic, not a new
untouched final test.

## Submit while existing evaluations run

Commit and push the implementation from the workstation first. Do not pull new
`src/` files into the HPC checkout that owns running evaluations: their final
source check would fail. Fetching and creating a detached worktree leaves those
checked-out files unchanged. No new permanent branch is created.

On the HPC, create the additional source checkout once:

```bash
cd /hpc/home/phi/rvalperga/chronotree
git fetch origin
git worktree add --detach ../chronotree_router_gap_weighted origin/master
```

Submit the one new fit using that source and the usual shared site/data paths:

```bash
cd /hpc/home/phi/rvalperga/chronotree
STMEM_GAP_SOURCE=/hpc/home/phi/rvalperga/chronotree_router_gap_weighted

PYTHONPATH="$STMEM_GAP_SOURCE/src:$STMEM_GAP_SOURCE" \
  .venv/bin/python "$STMEM_GAP_SOURCE/hpc/utility_router_gap_weighting.py" \
  --site hpc/site_b200_4gpu.env \
  --source-repo "$STMEM_GAP_SOURCE" \
  --baseline-name utility_router_std95k_preferences_20k \
  --name utility_router_std95k_preferences_20k_tree_gap_weighted \
  --partition aiq --gpu-type b200 \
  --cpus 4 --mem 16G --walltime 04:00:00 \
  --submit
```

Replace `--submit` with `--dry-run` to prepare and inspect without contacting
Slurm. It requests **one B200**, four CPUs and 16 GB for at most four hours.
The existing baseline fixes 20,000 steps and batch 256 (128 pairs). W&B uses
`chronotree-routers`. The fit's group/output identity separates it from the
unweighted experiment. Numbered checkpoints remain every 1,000 steps, with
training/development selection curves and additional weight statistics. The
fixed 20k endpoint is used in the paired report; no confirmation-best checkpoint
is selected. W&B run names include `gap-weighted`. Compare the unchanged
unweighted development preference/selection metrics across runs, rather than
treating weighted and unweighted training losses as the same objective.

Keep the extra worktree and its exported source while jobs or reports use them.
`--source-repo` selects code only: the site file still determines the main repo
for shared baseline lookup and new `runs/` and `hpc/generated/` artifacts. No
dataset copy, environment change or label regeneration is needed.

## Status, restart and report

Use the same interpreter/source prefix after opening another shell:

```bash
cd /hpc/home/phi/rvalperga/chronotree
STMEM_GAP_SOURCE=/hpc/home/phi/rvalperga/chronotree_router_gap_weighted

PYTHONPATH="$STMEM_GAP_SOURCE/src:$STMEM_GAP_SOURCE" \
  .venv/bin/python "$STMEM_GAP_SOURCE/hpc/utility_router_gap_weighting.py" \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_preferences_20k_tree_gap_weighted \
  --stage status

# Once the fit and its final offline evaluation are complete:
PYTHONPATH="$STMEM_GAP_SOURCE/src:$STMEM_GAP_SOURCE" \
  .venv/bin/python "$STMEM_GAP_SOURCE/hpc/utility_router_gap_weighting.py" \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_preferences_20k_tree_gap_weighted \
  --stage report
```

To restart an interrupted fit, repeat the submit command with `--resume`.
It resumes this new run's optimizer and step-addressed sampler. It cannot turn
an existing unweighted checkpoint into a weighted continuation. Active
allocations and completed fits are checked before another submission.

Artifacts are in:

```text
runs/utility_router_std95k_preferences_20k_tree_gap_weighted/
  manifest.json
  fits/tree_preference/{last.pt,step_*.pt,metrics.jsonl,evaluation/}
  report.md
  summary.json
hpc/generated/utility_router_std95k_preferences_20k_tree_gap_weighted/logs/
```

## Verification scope

CPU synthetic invariants cover calibration isolation, exact candidate exposure
and initialization, capped weighted gradients, signed/near-tied cases, unchanged
unweighted behavior, checkpoint identity, and exact interrupted resumption.
Launcher tests cover one-job dry-run/submission, baseline pinning, immutable
options, source isolation and paired reporting. No real fit, GPU work or Slurm
submission is performed locally for this change. Teacher architecture, encoder,
context construction and tensor shapes are unchanged. The combined targeted
suite passed **118 CPU tests**; Ruff, `git diff --check`, and
`uv run python scripts/generate_teacher_diagram.py --check` passed.
