# Single-reader student experiments

These jobs measure how well a policy can act when it specializes in one history reader. Each job trains its own student on the aligned expert action chunks. The first three inherit the full-history teacher's policy weights and freeze its encoders. They use the accepted teacher and completed hierarchy referenced by `hpc/generated/memory_fv140k_seed0/plan.json`.

| Run suffix | Training history | Initialization | Effective batch |
|---|---|---|---:|
| `tree_random` | One random TREE frontier | Selected teacher | Teacher batch (128 in the 140k recipe) |
| `flat_random` | Random FLAT leaves with residual summaries | Selected teacher | Teacher batch |
| `tree_effect` | Best of four complete random TREE frontiers | Selected teacher | Teacher batch |
| `tree_scratch` | One random TREE frontier, up to 128 historical tokens | Fresh CLIP-feature projection, point-cloud tokenizer, text encoder, adapter and action head | Twice the teacher batch (256) |
| `tree_scratch_b512` (opt-in) | One random TREE frontier, up to 512 historical tokens | Same from-scratch recipe as `tree_scratch` | Twice the teacher batch (256) |

The default arms fill a budget of 128 historical records or exhaust the available refinements. The opt-in scratch comparison raises this budget to 512. Current and goal inputs are additional. TREE splits preserve every available leaf exactly once. FLAT assigns unselected leaves to source/modality residuals. Every arm retains the causal observation prefix and uses the same fixed budget during validation. Router fitting is a separate, checkpoint-specific validation experiment. All arms use the teacher’s frozen OpenAI CLIP RN50 layer1 descriptors attached to the front- and wrist-camera points. The scratch students read the existing per-point descriptor files during training and learn their own projections and tokenizers. The teacher-initialized arms read the selected teacher’s cached tokens, which already encode those descriptors. During rollouts all arms extract descriptors from the live camera images.

For `tree_effect`, each training decision supplies up to four distinct random cuts of the same observed history. Each cut predicts the expert flow target from the same probe noise and time. The current student's lowest masked MSE wins. The winner receives the ordinary gradient update on a separate noise/time draw. The expert target is used to choose a context only during training. During validation the packet controller chooses refinements without access to the expert target. The training metrics `train/refinement_distinct_candidates_mean` and `train/refinement_discovery_mean_minus_selected_mse` show how often there was a choice and how much the winner gained on its probe.

## Run on the HPC

From the checkout containing these changes, submit the four original jobs with

```bash
cd /hpc/home/phi/rvalperga/chronotree
.venv/bin/python hpc/reader_students.py --site hpc/site_b200_4gpu.env --submit
```

The jobs are independent. Each requests 2 B200s on `aiq`, 64 CPUs, 192 GB of host memory and up to 72 hours. Each student trains for 200,000 total optimizer updates across allocations, with learning-rate decay scheduled to that endpoint. Both GPUs train using DDP. The scratch microbatch is 4 per GPU with gradient accumulation and encoder activation checkpointing. The frozen arms use a microbatch of up to 64 per GPU. The existing prepared point clouds, CLIP descriptor files, teacher-specific token caches and revision-level alignment evidence can all be reused.

The default campaign is `reader_students_140k`. Use `--dry-run` to render and inspect the four scripts, or `--arms tree_scratch` to run a single arm. After a walltime stop, repeat the original command with `--resume --submit`. Active and complete arms are skipped. Scientific settings and the source revision fingerprint are checked on repeat submissions. If you rendered the earlier XYZRGB-only scratch arm, use a fresh name such as `--name reader_students_140k_clip` for the corrected run.

For the additional 512-token scratch job, run:

```bash
cd /hpc/home/phi/rvalperga/chronotree
.venv/bin/python hpc/reader_students.py --site hpc/site_b200_4gpu.env \
  --name reader_students_140k_clip_200k --arms tree_scratch_b512 \
  --scratch-no-recompute --submit
```

This creates `runs/reader_students_140k_clip_200k_tree_scratch_b512/seed0/compact/` with its own W&B run. The command matches the 128-token scratch resume recipe with encoder recomputation disabled. Omit `--scratch-no-recompute` to match a 128-token comparison running with activation checkpointing. Use the same command with `--resume` after a walltime stop.

## Six teacher-initialized runs

The following command submits six independent allocations. Each starts at optimizer step zero with the accepted 140k teacher's weights, a fresh optimizer and schedule, and effective batch 128. Slurm, W&B and the run directories use the names below.

```bash
cd /hpc/home/phi/rvalperga/chronotree
.venv/bin/python hpc/reader_students.py --a2a --submit
```

| Name | Random history reader | Tokenizer during training | History budget | Allocation |
|---|---|---|---:|---|
| `a2a_01` | TREE | Frozen | 512 | 2 B200s on `aiq` |
| `a2a_02` | FLAT | Frozen | 512 | 2 B200s on `aiq` |
| `a2a_03` | TREE | Trainable | 512 | 2 B200s on `aiq` |
| `a2a_04` | FLAT | Trainable | 512 | 2 B200s on `aiq` |
| `a2a_05` | TREE | Trainable | 128 | 2 H200s on `gpuq` |
| `a2a_06` | FLAT | Trainable | 128 | 2 H200s on `gpuq` |

If a retry repeatedly gets the same unavailable GPUs, pass `--exclude <node>` on that arm's submission. For example, `--arms a2a_04 --resume --exclude ainode04 --submit` requests a new allocation and records the exclusion in its attempt plan. The launcher loads `last.pt` if present or starts at student step zero if startup failed before a checkpoint.

Each allocation requests 36 hours, with a training target of 200k updates. The pretrained CLIP feature extractor and teacher text encoder stay frozen in every run. When the point-cloud tokenizer is trainable, the optimizer updates its CLIP feature projection and point-cloud encoder alongside the policy. Those students encode the observed points with their current weights at training and validation time. The frozen arms reuse the accepted teacher's encoded cache. The live arms use a per-GPU microbatch of 4 and the frozen arms use 64. Use `--dry-run` in place of `--submit` to render the plans or `--arms a2a_03 a2a_04` in place of `--a2a` to select a subset.

## Training diagnostics and paired router validation

Every ten optimizer updates the target-free attention probe uses fixed demonstration decisions and a fixed random frontier in the student's own reader family. In W&B, `attention/mass_history` is the fraction of decoder cross-attention on history. `attention/entropy_history_visual` measures how that mass is spread across historical visual tokens. `attention/entropy_all` covers the entire decoder context. The best-of-four arm uses a deployable random TREE frontier for this diagnostic. The probe and the training candidate comparison answer different questions.

Every 2,000 optimizer updates, rank zero can snapshot one student and launch the following sequence on its first GPU. Both training ranks continue. A busy sequence causes the new boundary to be skipped, with no backlog. The default cycle runs 600 validation episodes in total.

1. With the snapshot frozen, sample 256 deterministic training decision positions, collect up to two partial histories per decision and compare up to eight equal-cost candidate packets. A label measures the reduction in the student's masked expert flow-matching error after the packet, averaged over four shared noise and time draws. Students with a trainable tokenizer compute these representations with the snapshot's own encoder. Students with a frozen tokenizer reuse the accepted teacher's encodings. Each snapshot gets new labels and a freshly initialized regression router fitted for 10,000 updates. The number of valid candidates depends on the available history.
2. Run the random-packet control, then the 5,000-update router, then the 10,000-update router. All three use the same student, its configured history cap (128 or 512), proposal and execution rules, simulation seed and official validation roster. The default 200 episodes allocate 13 to each of the first eight configured tasks and 12 to each of the others. Each replan executes eight of the sixteen predicted targets. No videos are saved. The earlier random-frontier validation used a different proposal rule.
3. In the training run's W&B dashboard, compare `rollout/random_packet_success_rate`, `rollout/router_5k_success_rate` and `rollout/router_10k_success_rate` against `rollout/checkpoint_step`. Values are fractions of episodes. The corresponding `*_macro_success` curves give tasks equal weight. Best-checkpoint selection uses macro success on a complete, error-free arm. A failed arm has its own receipt. A matched comparison requires all three results.

Each original arm writes under `runs/<campaign>_<arm>/seed0/compact/`. The six new runs use `runs/a2a_01/seed0/compact/` through `runs/a2a_06/seed0/compact/`.

| File | Meaning |
|---|---|
| `last.pt`, `step_00010000.pt`, … | Resumable weights and numbered snapshots every 10k |
| `best_loss.pt` | Lowest global training minibatch flow loss |
| `best_random_packet.pt` | Best random-packet student |
| `best_router_5k.json`, `best_router_10k.json` | Each names both the router and the matching student checkpoint |
| `router_rollouts/protocol.json`, `router_rollouts/step_*/result.json` | Fixed roster, per-step outcomes and skipped/failed receipts |
| `router_rollouts/step_*/evaluation.log` | Label generation, fitting and simulation output |
| `rollouts/`, `best_rollout.pt` | Earlier random-frontier panels and their selected student, for runs started before the router protocol |

Temporary router endpoints are available while their panel is in flight. Once collected, the best pair for each endpoint survives until superseded. Selecting a best checkpoint on this roster makes its score a validation selection result.

The periodic fit uses 256 decisions to limit relabeling time, especially when the scratch tokenizer changes. Choose `--router-fit-states 16000` before the first panel to use the size of the earlier large router experiment. Keep that count fixed for the campaign. The standalone command accepts the same option and separates results for different fitting-set sizes.

## Updating the 200k runs

W&B records the original training source at commit `53ba4a2`. For an active job, send the batch process `USR1` to request an optimizer-boundary checkpoint and wait for the allocation to leave the queue. Then update the checkout and run:

```bash
.venv/bin/python hpc/reader_students.py --site hpc/site_b200_4gpu.env \
  --name reader_students_140k_clip_200k --resume --upgrade-monitoring --submit
```

This reuses the saved optimizer, schedule, exact training configuration and W&B identity. Repeat this command on subsequent resumes of a migrated run. Completed jobs are skipped. To test removing encoder recomputation, append `--scratch-no-recompute`. This runtime option keeps the scratch microbatch and sample counts fixed and uses additional GPU memory. Check `training/activation_checkpointing` and compare `train/gpu_peak_allocated_bytes_rank` and `train/step_seconds` on long-history updates. Include the flag again on future resumes if keeping this option.

For a finished student, launch the same sequence standalone. Run the following in the HPC checkout after updating it. Use a numbered checkpoint for a specific optimizer step. With `last.pt` the worker pins the file it finds **when the allocation starts**.

```bash
sbatch --job-name=student-router-panel --partition=aiq --gres=gpu:b200:1 \
  --cpus-per-task=16 --mem=96G --time=24:00:00 \
  --wrap='.venv/bin/python scripts/evaluate_student_routers.py --checkpoint runs/reader_students_140k_clip_200k_tree_effect/seed0/compact/step_00200000.pt'
```

The standalone results and separate W&B evaluation identity are under `checkpoint_evaluations/step_<step>_<sha-prefix>/` beside the checkpoint. An existing complete result for that exact file is reused.

## B200 timing check, December 6

W&B samples from optimizer steps 401–6,499 gave the following medians. Each column uses the per-update rank-zero metric; the samples come from separate runs.

| Metric | Scratch TREE | Full-history teacher |
|---|---:|---:|
| Seconds/update | 13.88 | 2.66 |
| GPUs × local examples/update | 2 × 128 | 4 × 32 |
| Microbatch × accumulation | 4 × 32 | 8 × 4 |
| History tokens/example at decoder | 127 | 5,393 |
| History leaves encoded per rank/update | 647,984 | 172,576 |
| Exposed CLIP feature wait per rank/update | 3.11 s | 0.55 s |
| Main data queue wait per rank/update | 0.14 s | 0.03 s |

Per GPU this corresponds to approximately 9.2 versus 12.0 examples/s. The history budget applies after tokenization. On the original scratch run, four times the examples per GPU, checkpoint recomputation and the synchronous frontier construction all preceded the action update. Descriptor wait accounts for part of the difference. Timings do not isolate every kernel or competition from concurrent validation. [Scratch student](https://wandb.ai/ricvalp/chronotree/runs/bb0b10963f48b72c), [reference teacher](https://wandb.ai/ricvalp/chronotree/runs/9cb42f0d49592774).

## Implementation checks

The six-run launcher test checks each Slurm script, including its GPU model, walltime, two distributed ranks, reader, budget and step-zero initialization. Synthetic training checks compare both trainable readers against the teacher before the first update, then verify that the visual projection and decoder change while text weights and action normalization stay fixed. A separate two-rank Gloo check exercises the FLAT training entry point. Rollout tests exercise the serial validation sequence, busy-cycle skipping and best-pair retention. Cluster throughput and walltime to 200k updates remain unmeasured for these six runs.

The frozen arms read selected records from the existing hierarchy. FLAT limits candidate ranking to the top feasible budget, and repeated accesses reuse the episode index. Best-of-four reads the union of candidate nodes once. The scratch arm reads complete prepared sensor arrays in bulk and uses differentiable reductions for the chosen regions. Snapshot promotion uses hard links on supporting filesystems to avoid serializing identical weights multiple times.

With prepared centers, worker processes now plan the scratch TREE cut directly from the CPU geometry before encoding. The differentiable reductions still run on the GPU. Synthetic CPU tests check exact cut, metadata and gradient agreement against the former encoded-geometry path and cover the serial panel, retention and recovery behavior. A bounded real-data check on VideoUnmask used 109 historical frames and 3,488 causal leaves with a local student descended from the 140k teacher. The two candidate packets had finite gains of opposite sign. End-to-end B200 throughput and the duration of a full 600-episode cycle need measurement on the cluster.
