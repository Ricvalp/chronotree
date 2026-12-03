# Router data-size and label-reliability comparison

This follow-up keeps the S_STD95k compact policy, teacher140k cache, router MLP,
candidate construction, B128 budget, eight-target executed prefix, held-out
development states, and 5,000-update/batch-256 fitting schedule fixed. It compares
the existing 4,096 requested fitting decisions (4,063 with candidate contexts)
against 16,384 requested decisions. Both TREE and FLAT use the same decisions.

The new states are sampled with the existing task/episode/phase-balanced sampler.
With unchanged data and seed, the smaller state list is nested in the larger
one. This mainly adds timepoints within already represented training episodes.
It does not create 16,384 independent episodes. Equal updates compare data size
at a fixed optimization budget; they do not give both datasets equal epochs.

The larger dataset retains four discovery and four confirmation draws. Increasing
label accuracy is a **separate diagnostic**, not another uncontrolled change in
the larger dataset. No confirmation measurements enter router gradients.

## 1. Prepare and label 16k states

These commands already work in the existing checkout. A new name is required;
existing label manifests cannot be appended or edited. Encoded/hierarchy caches
and the frozen policy are reused, while labels are regenerated for the new plan.

```bash
cd /hpc/home/phi/rvalperga/chronotree

.venv/bin/python hpc/utility_routers.py \
  --site hpc/site_b200_4gpu.env \
  --parent-manifest runs/router_utility_teacher140k/manifest.json \
  --checkpoint runs/utility_router_std95k/frozen/student.pt \
  --student S_STD --development-step 95000 \
  --name utility_router_std95k_16k \
  --fit-states 16384 --steps 5000 \
  --label-shards 8 --max-concurrent 8 \
  --partition aiq --gpu-type b200 \
  --stage prepare --submit

.venv/bin/python hpc/utility_routers.py \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_16k \
  --stage labels --resume --submit
```

The second command may be run immediately: it records a dependency on the active
preparation allocation. Preparation requests one B200, eight CPUs and 64 GB RAM
for up to two hours. The label array has eight independent workers, each one
B200, eight CPUs and 64 GB RAM for up to four hours. These are scheduling limits,
not duration estimates. Jobs use typed `gpu:b200:1` on `aiq`, without exclusive
node requests.

Use the stages above instead of `--stage all`, which would also launch the older
immediate/packet fits. If interrupted, repeat the relevant stage with `--resume`;
active allocations and completed label states are reused.

```bash
.venv/bin/python hpc/utility_routers.py \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_16k --stage status
```

Wait for `stages.prepare` and `stages.labels` to be true. Fit entries from the
older immediate/packet plan can remain false: those fits are not part of this
comparison. Labels live in `runs/utility_router_std95k_16k/labels/`; logs are in
`hpc/generated/utility_router_std95k_16k/logs/`.

## 2. Run the separate reliability check concurrently

Push the new launcher/diagnostic scripts and pull them on the HPC before using
this command. This change adds files under `hpc/`, `scripts/`, `tests/`, and
`docs/`, and does not change `src/**/*.py`. The existing simulator launcher's
source-content hash therefore remains unchanged for this change alone. Do not
combine it with unrelated model-source changes while those evaluations run.

```bash
.venv/bin/python hpc/utility_label_reliability.py \
  --site hpc/site_b200_4gpu.env \
  --pilot-name utility_router_std95k \
  --name utility_router_std95k_label_reliability \
  --states 64 --workers 4 --max-concurrent 4 \
  --partition aiq --gpu-type b200 \
  --cpus 8 --mem 64G --walltime 02:00:00 \
  --submit
```

This selects fixed fitting states without consulting gains and preserves their
original current observation, expert targets, history contexts, and candidate
packets. Development/reserved states are excluded. It replays the original four
discovery seeds, adds twelve independent discovery-extension draws, and measures
sixteen fresh confirmation draws. The comparisons use nested averages over
4/8/16 discovery draws against the same independent confirmation bank. The
original context order and default inference batch size of 32 are preserved.
Archived-versus-replayed four-draw differences are reported separately so that
numerical changes are not mistaken for noise-averaging improvements.

The diagnostic checks both candidate ordering and the confirmed gain of the
discovery-selected candidate relative to a random candidate. Exact maximum ties
are averaged, matching the fitting evaluator; the 1e-4 near-tie tolerance is used
for descriptive ordering metrics only. Ties and harmful refinements remain in
the outputs. A confirmation-best candidate is descriptive
headroom within this finite panel, not an achievable oracle policy. These are
expert-state flow-loss measurements, not closed-loop success rates.

Four workers each request one B200, eight CPUs and 64 GB RAM for up to two hours.
The worker loads the **original pilot's frozen source code**. The new standalone
diagnostic script is copied into its own content-addressed directory and hashed
as an immutable input; no original source export or label artifact is rewritten.
Progress logs to the `chronotree-routers` W&B project. This can run concurrently
with the 16k label array and the already submitted simulator evaluations.

```bash
.venv/bin/python hpc/utility_label_reliability.py \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_label_reliability --stage status

# Once all workers are complete, aggregate the CPU-only report.
.venv/bin/python hpc/utility_label_reliability.py \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_label_reliability --stage report

cat runs/utility_router_std95k_label_reliability/report.md
```

To restart incomplete work, use the same name with `--submit --resume`. Status
reads receipts only; it is not content verification. Reporting retains partial
status and missing-state counts if invoked early. Measurements/receipts are in
`runs/utility_router_std95k_label_reliability/`; Slurm logs are in
`hpc/generated/utility_router_std95k_label_reliability/logs/`.

## 3. Fit the matched four routers after labels finish

```bash
.venv/bin/python hpc/utility_router_preferences.py \
  --site hpc/site_b200_4gpu.env \
  --pilot-name utility_router_std95k_16k \
  --name utility_router_std95k_preferences_16k \
  --steps 5000 --batch 256 \
  --partition aiq --gpu-type b200 \
  --cpus 4 --mem 16G --walltime 02:00:00 \
  --submit
```

This submits TREE regression, TREE preference, FLAT regression and FLAT
preference. Each uses one B200. Compare these fixed endpoints with the existing
`utility_router_std95k_preferences` endpoints, using the same development and
official-validation configurations. Both objectives use completed-packet gains;
this is not the earlier immediate-versus-packet comparison.

```bash
.venv/bin/python hpc/utility_router_preferences.py \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_preferences_16k --stage status

# After all four fits and their endpoint evaluations complete:
.venv/bin/python hpc/utility_router_preferences.py \
  --site hpc/site_b200_4gpu.env \
  --name utility_router_std95k_preferences_16k --stage report
```

The report is `runs/utility_router_std95k_preferences_16k/report.md`. Each
`fits/{tree,flat}_{regression,preference}/` contains checkpoints, training and
development curves, and the offline endpoint evaluation. W&B remains
`chronotree-routers`. More fitting data and/or more repeatable labels do not by
themselves establish better simulator success; retain the matched random
controls in subsequent closed-loop comparisons.

## Verification scope

The reliability addition uses synthetic CPU checks for nested draw averaging,
independent confirmation, fitting-only state selection, exact context matching,
immutable launch inputs, partial/resumable outputs, and Slurm dry-run behavior.
The focused suite passed **33 CPU tests**; Ruff, `git diff --check`, and the
teacher-diagram snapshot check passed. The measured `src/` SHA256 is unchanged
from HEAD (`a146e5ee18a560251be8b4021aefd9e7b3999da8bbad5d60dd604295999de837`).
No real label generation, training, GPU inference or HPC submission is performed
locally as part of this implementation. The teacher architecture is unchanged.
