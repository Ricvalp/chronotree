# Within-context audit and matched preference fitting

This follow-up reuses the completed S_STD95k expert-FM labels from
`utility_router_std95k`. It changes the scorer fitting objective, with fresh
matched baselines. The student, observation features, packet candidates, causal
coverage, B128 budget, H16 targets, eight executed targets and eight flow steps
remain fixed. No new teacher/student training, preparation or label generation
is required. Original pilot manifests, labels and fitted routers are retained.

## What is compared

Four independent fits train TREE/FLAT × regression/preference. Both objectives
use **completed-packet full-chunk discovery gains**, since the deployed controller
executes a completed packet. These are not a new immediate-versus-packet study.

Within each reader, both fits start with the same MLP initialization and see
exactly the same candidate rows: sample a fitting context uniformly, then two
distinct candidates uniformly within it. Candidates in a context have equal
actual token cost. Each batch contains 128 pairs, or 256 candidate rows. A
private step-addressed random stream preserves matching and resumption.

- Regression fits the two signed gains with the existing Smooth L1 objective
  and a scale computed from fitting/discovery gains only.
- Preference fits `softplus(-sign(g_a-g_b) * (score_a-score_b))` on pairs whose
  discovery gain difference exceeds 0.0001. This is a fixed numerical tolerance,
  not a statistical confidence threshold. Helpful-versus-harmful and
  harmful-versus-more-harmful comparisons remain included.

Neither training pair selection nor gradients use confirmation measurements or
development labels. Near-tied pairs have no preference gradient; an all-tie
batch skips the preference optimizer update. The fixed endpoint is 5,000 matched
candidate batches, with update-performed counts logged. Both arms therefore
have the same candidate exposure; actual gradient-update counts are explicit.
Single-candidate contexts cannot form pairs and are excluded from both fitting
arms, but remain in all-context evaluation. No confirmation-selected best
checkpoint is used: evaluate the fixed final checkpoint.

This fresh regression baseline also uses paired sampling. Comparing only the
new preference fit to the old pilot would confound the objective with sampling.

## 1. Audit the existing labels on the CPU

After committing/pushing this implementation, pull it on the HPC:

```bash
cd /hpc/home/phi/rvalperga/chronotree
git pull --ff-only

.venv/bin/python scripts/audit_utility_contexts.py \
  --labels runs/utility_router_std95k/labels \
  --output runs/utility_router_std95k/context_audit
```

The script reads verified scalar labels, with no model inference. It reports
within-context candidate spread, discovery-selected choices measured on
independent confirmation, near ties, all-negative contexts, and episode-aware
uncertainty. All eligible contexts remain in the principal denominators.
It also compares immediate-selected and packet-selected **completed packets**
without changing the full-chunk selection rule for executed-prefix outcomes.
Use a fresh output directory; existing reports are not overwritten.

The copied distribution report contains enough verified scalar data to run the
same audit on the workstation without the original HPC paths:

```bash
uv run python scripts/audit_utility_contexts.py \
  --distribution-report runs/chronotree_gain_distribution \
  --output runs/chronotree_context_audit
```

This local audit has been run on the real copied report. Across 256 development
contexts per reader, packet choices selected on discovery improve independent
confirmation gain over uniformly random candidates by 0.006183 for FLAT
(95% episode interval 0.003987–0.008846) and 0.005800 for TREE
(0.003775–0.007971). These are diagnostic expert-loss choices, not deployed
router performance or simulator success. Original raw noise-draw files are not
available locally; this path verifies the completed distribution export.

## 2. Submit four matched fits

```bash
.venv/bin/python hpc/utility_router_preferences.py \
  --site hpc/site_b200_4gpu.env \
  --pilot-name utility_router_std95k \
  --name utility_router_std95k_preferences \
  --steps 5000 --batch 256 \
  --partition aiq --gpu-type b200 \
  --walltime 02:00:00 \
  --dry-run
```

The launcher verifies the original pilot using its original exported runtime,
records an adoption receipt, verifies the complete label inventory and freezes
the new committed source. No old source guard is disabled without this explicit
adoption. Review `hpc/generated/utility_router_std95k_preferences/plan.json`, then:

```bash
.venv/bin/python hpc/utility_router_preferences.py \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_preferences \
  --submit
```

Each job requests **one B200 on aiq, four CPUs, 16 GB RAM and two hours**. All four
are independent and can run concurrently subject to Slurm quota. The wall time
is a scheduling limit, not a measured duration estimate. Each job trains and
then evaluates its own fixed final checkpoint. Partial training exits cannot
release evaluation as if training finished. Only `--submit` contacts Slurm.

W&B uses `chronotree-routers`, with the objective in each run name. Metrics include
training and development discovery preference loss/accuracy, regression loss
where meaningful, and independently confirmed selected gain versus random and
UNIFORM. Raw losses from the two objectives have different scales; compare
selection outcomes. All-context summaries retain ties and harmful refinements;
separate descriptive subsets use discovery-defined context strata.

```bash
.venv/bin/python hpc/utility_router_preferences.py \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_preferences --stage status

# After all four fits and their offline evaluations finish:
.venv/bin/python hpc/utility_router_preferences.py \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_preferences --stage report
```

Results are in `runs/utility_router_std95k_preferences/report.md`, `summary.json`,
and `fits/{tree,flat}_{regression,preference}/`. Logs are in
`hpc/generated/utility_router_std95k_preferences/logs/`.
To resume interrupted work, repeat the submit command with `--resume`.
Active allocations are reused, and completed fits are checked before skipping.

## 3. Evaluate complete memory allocations

Once all four fits finish, compare their full budget-filling routes, plus TREE
random, FLAT random and UNIFORM on all 128 fixed development decisions:

```bash
.venv/bin/python hpc/utility_router_routes.py \
  --site hpc/site_b200_4gpu.env \
  --preference-name utility_router_std95k_preferences \
  --name utility_router_std95k_preferences_routes \
  --workers 4 --max-concurrent 4 \
  --partition aiq --gpu-type b200 \
  --walltime 04:00:00 \
  --submit
```

This is an offline policy-inference diagnostic, not simulation. Four independent
workers each request one B200, eight CPUs and 64 GB RAM. It reuses the fitting
comparison's frozen runtime and validates all four final checkpoints before
launch. All routes finish before expert targets or fresh measurement noise enter
loss evaluation. The paired confirmation report includes preference versus
regression, each versus its matched random reader, and each versus UNIFORM.

```bash
.venv/bin/python hpc/utility_router_routes.py \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_preferences_routes --stage status

# When complete:
.venv/bin/python hpc/utility_router_routes.py \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_preferences_routes --stage report
```

Read `runs/utility_router_std95k_preferences_routes/report.md`. The unchanged
candidate protocol and route constructor remain shared with online deployment.
These development measurements do not consume the reserved final partition.
Inspect complete-route gains before scheduling a further simulator comparison.

## Validation scope

Tests use explicitly synthetic CPU data to check matched candidate exposure,
confirmation/development isolation, ties and signed gains, deterministic resume,
fit identity/receipt checks, dry-run and submission behavior, and exact causal
coverage with the new objective names. The real CPU audit above was run locally.
No real router fits, GPU inference, Slurm submission or new simulation ran locally
for this change. Teacher architecture and tensor shapes are unchanged.
The final targeted suite passed 100 CPU tests; Ruff and `git diff --check`
passed. The teacher diagram's code/config snapshot check also passed unchanged.

## Capped-gap weighting follow-up

The separate [TREE preference weighting ablation](utility_router_gap_weighting.md)
reuses the completed 20k baseline with identical candidate exposure. It weights
pair losses by capped fitting-only discovery gaps, retaining harmful candidates
and the full unweighted evaluation distribution. It submits one new fit and does
not alter this four-arm comparison.
