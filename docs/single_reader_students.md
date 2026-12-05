# Single-reader student experiments

These four jobs measure how well a policy can act when it specializes in one history reader. Each job trains its own student on the aligned expert action chunks. The first three inherit the full-history teacher's policy weights and freeze its encoders. They use the accepted teacher and completed hierarchy referenced by `hpc/generated/memory_fv140k_seed0/plan.json`.

| Run suffix | Training history | Initialization | Effective batch |
|---|---|---|---:|
| `tree_random` | One random TREE frontier | Selected teacher | Teacher batch (128 in the 140k recipe) |
| `flat_random` | Random FLAT leaves with residual summaries | Selected teacher | Teacher batch |
| `tree_effect` | Best of four complete random TREE frontiers | Selected teacher | Teacher batch |
| `tree_scratch` | One random TREE frontier | Fresh CLIP-feature projection, point-cloud tokenizer, text encoder, adapter and action head | Twice the teacher batch (256) |

All arms fill a budget of 128 historical records or exhaust the available refinements. Current and goal inputs are additional. TREE splits preserve every available leaf exactly once. FLAT assigns unselected leaves to source/modality residuals. Every arm retains the causal observation prefix and uses the same fixed budget during validation. No router is trained. All four arms use the teacher’s frozen OpenAI CLIP RN50 layer1 descriptors attached to the front- and wrist-camera points. The scratch arm reads the existing per-point descriptor files during training and learns its own projection and tokenizer. The other arms read the selected teacher’s cached tokens, which already encode those descriptors. During rollouts all four extract descriptors from the live camera images.

For `tree_effect`, each training decision supplies up to four distinct random cuts of the same observed history. Each cut predicts the expert flow target from the same probe noise and time. The current student's lowest masked MSE wins. The winner receives the ordinary gradient update on a separate noise/time draw. The expert target is used to choose a context only during training. During rollouts the policy receives one random TREE frontier. The training metrics `train/refinement_distinct_candidates_mean` and `train/refinement_discovery_mean_minus_selected_mse` show how often there was a choice and how much the winner gained on its probe.

## Run on the HPC

From the checkout containing these changes, submit all four jobs with:

```bash
cd /hpc/home/phi/rvalperga/chronotree
.venv/bin/python hpc/reader_students.py --site hpc/site_b200_4gpu.env --submit
```

The jobs are independent. Each requests 2 B200s on `aiq`, 64 CPUs, 192 GB of host memory and up to 72 hours. Each student trains for 200,000 total optimizer updates across allocations, with learning-rate decay scheduled to that endpoint. Both GPUs train using DDP. The scratch microbatch is 4 per GPU with gradient accumulation and encoder activation checkpointing. The frozen arms use a microbatch of up to 64 per GPU. The existing prepared point clouds, CLIP descriptor files, teacher-specific token caches and revision-level alignment evidence can all be reused.

The default campaign is `reader_students_140k`. Use `--dry-run` to render and inspect the four scripts, or `--arms tree_scratch` to run a single arm. After a walltime stop, repeat the original command with `--resume --submit`. Active and complete arms are skipped. Scientific settings and the source revision fingerprint are checked on repeat submissions. If you rendered the earlier XYZRGB-only scratch arm, use a fresh name such as `--name reader_students_140k_clip` for the corrected run.

## Follow training and validation

Every 2,000 optimizer updates the training process snapshots the weights and can start one asynchronous evaluation coordinator. By default four simulator processes share the first training GPU. If a previous panel is still running, that boundary is recorded as skipped. There is no queue of overdue evaluations. An ordinary training finish drains the last active evaluation. An allocation interrupted by a walltime signal can resume its pending evaluation alongside training.

The fixed panel contains 200 official validation episodes, with 13 on the first eight tasks and 12 on the remaining eight in configuration order. All four policies use the same episode list, simulation settings and evaluation seed. They predict 16 targets at 10 Hz and execute eight per replan. The rollout controls `--eval-every`, `--eval-episodes` and `--eval-workers` apply when creating a campaign. Videos are disabled on these frequent panels.

W&B uses the site's training project (`chronotree` by default) and the campaign/arm name for each run. Look at `rollout/macro_success` for the equal-task mean or `rollout/success_rate` for successes divided by 200. Both use a 0–1 scale and are plotted at the evaluated checkpoint's step. `train/step_seconds` and `train/data_wait_seconds_rank` help quantify interference from the rollouts.

Each arm writes under `runs/reader_students_140k_<arm>/seed0/compact/`.

| File | Meaning |
|---|---|
| `last.pt` | Most recently saved resumable update, including on an orderly stop |
| `best_loss.pt` | Lowest global **training minibatch** flow loss across optimizer updates |
| `best_rollout.pt`, `best_rollout.json` | Highest macro success on a complete, error-free validation panel, with its step and score. Ties keep the earlier checkpoint. |
| `step_00010000.pt`, `step_00020000.pt`, … | Retained snapshots every 10,000 updates |
| `rollouts/protocol.json` | Exact fixed validation roster and reader settings |
| `rollouts/step_*/result.json` | Completed, skipped or failed panel receipts |
| `rollouts/step_*/evaluation/summary.json` | Detailed task and episode outcome counts |
| `rollouts/step_*/evaluation.log` | Evaluation process log |

Best loss is a noisy training diagnostic. Use the fixed validation panel for rollout checkpoint selection and distinguish that selection score from a separately evaluated final result.

## Implementation checks

The frozen arms read selected records from the existing hierarchy. FLAT limits candidate ranking to the top feasible budget, and repeated accesses reuse the episode index. Best-of-four reads the union of candidate nodes once. The scratch arm reads complete prepared sensor arrays in bulk and uses differentiable reductions for the chosen regions. Snapshot promotion uses hard links on supporting filesystems to avoid serializing identical weights multiple times.

Synthetic CPU checks cover agreement with the serial rollout readers, exact coverage, tokenizer gradients, two-rank training and resume, checkpoint selection, and busy/preempted validation. The tests and the local prepared-array timing do not measure throughput on B200s or the duration of a 200-episode panel.
