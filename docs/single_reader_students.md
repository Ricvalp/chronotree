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

1. With the snapshot frozen, generate exactly 16,000 labeled candidate refinements, 1,000 per task. The sampler visits distinct fitting decisions in a fixed random order, testing up to two partial histories and eight equal-cost alternatives per history. At a given history budget, TREE and FLAT use the same decisions and a matched number of candidate labels from each prefix stratum. A label is the reduction in the student's masked expert flow-matching loss after adding the packet, averaged over four shared noise and time draws. Zero and negative gains count. A trainable tokenizer computes representations with the snapshot's own encoder. A frozen tokenizer reuses the teacher's cached encodings. The 5k and 10k endpoints come from one router fitted on the same labels.
2. Run the random-packet control, then the 5,000-update router, then the 10,000-update router. All three use the same student, its configured history cap (128 or 512), proposal and execution rules, simulation seed and official validation roster. The default 200 episodes allocate 13 to each of the first eight configured tasks and 12 to each of the others. Each replan executes eight of the sixteen predicted targets. No videos are saved. The earlier random-frontier validation used a different proposal rule.
3. In the training run's W&B dashboard, compare `rollout/random_packet_success_rate`, `rollout/router_5k_success_rate` and `rollout/router_10k_success_rate` against `rollout/checkpoint_step`. Values are fractions of episodes. The corresponding `*_macro_success` curves give tasks equal weight. Best-checkpoint selection uses macro success on a complete, error-free arm. A failed arm has its own receipt. A matched comparison requires all three results.

Each original arm writes under `runs/<campaign>_<arm>/seed0/compact/`. The six new runs use `runs/a2a_01/seed0/compact/` through `runs/a2a_06/seed0/compact/`.

| File | Meaning |
|---|---|
| `last.pt`, `step_00010000.pt`, … | Resumable weights and numbered snapshots every 10k |
| `best_loss.pt` | Lowest global training minibatch flow loss |
| `router_rollouts/labels_16000/best_random_packet.pt` | Best random-packet student for the 16k-label comparison |
| `router_rollouts/labels_16000/best_router_5k.json`, `best_router_10k.json` in the same directory | Each names the router and student checkpoint, relative to the receipt directory |
| `router_rollouts/labels_16000/protocol.json`, `step_*/result.json` under the same directory | Fixed roster, per-step outcomes and skipped/failed receipts |
| `router_rollouts/labels_16000/step_*/evaluation.log` | Label generation, fitting and simulation output |
| `rollouts/`, `best_rollout.pt` | Earlier random-frontier panels and their selected student, for runs started before the router protocol |

Temporary router endpoints are available while their panel is in flight. Once collected, the best pair for each endpoint survives until superseded. Selecting a best checkpoint on this roster makes its score a validation selection result.

The launcher and standalone command default to `--router-fit-labels 16000`. W&B records `rollout/fit_candidate_labels` at fit completion and `rollout/fit_labels_requested` with the scores. Each fit's `routers/fit.json` includes the number of decisions visited and candidate labels per task. The earlier `--router-fit-states 256` protocol gave up to 4,096 labels. Its existing panels remain under `router_rollouts/step_*` with best receipts in the training directory. Switching protocols starts a new evaluation series on disk. A stopped, partly completed panel from the old protocol stays in its original directory. Active allocations continue using their launch-time settings.

### Reading the W&B charts

Use the three phase-specific success series listed above and set their x-axis to `rollout/checkpoint_step`. For example, the first `a2a_01` panel scored the step-2,000 student. Its random, 5k-router and 10k-router results arrived at training steps 40,552, 74,772 and 111,599. The 600 episodes and router fit took about 15 hours 36 minutes. Each series therefore has one measurement for that student. The next panel started at step 112,000. [a2a_01 run](https://wandb.ai/ricvalp/chronotree/runs/c4f182317319d33d)

Use `progress/step` for attention, training and the new `rollout_progress/random_packet_percent`, `rollout_progress/router_5k_percent` and `rollout_progress/router_10k_percent` series. These percentages count completed episodes out of 200 per phase. The trainer checks the active phase's summary at most once per minute and publishes changes plus the final count. Each success score is published after the complete phase passes validation. A rollout best score is available in the run summary. The older `rollout/success_rate` curve belongs to the single random-frontier protocol. Previously saved W&B panels can still reference those older metrics.

Existing trainers pick up the progress series on their next launch. To see the current phase and episode counts directly on the HPC, run this in the main checkout:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

for name in ("a2a_01", "a2a_02"):
    root = Path("runs") / name / "seed0/compact/router_rollouts"
    if (root / "labels_16000/protocol.json").exists():
        root = root / "labels_16000"
    try:
        panel = json.loads((root / "pending.json").read_text())
    except FileNotFoundError:
        print(name, "between panels")
        continue
    step, phase = panel["step"], panel["phase"]
    summary = root / f"step_{step:08d}" / phase / "summary.json"
    counts = json.loads(summary.read_text())["overall"] if summary.exists() else {}
    print(name, step, phase, f"{counts['completed']}/{counts['planned']}" if counts else "")
PY
```

### Recovering the failed December 6 allocations

The four trainable-tokenizer arms stopped after logging step 10. Job 90413's traceback identifies a write to an inference tensor during the first attention probe. The CUDA descriptor reader now allocates its reusable pinned buffers as ordinary tensors before its background thread fills the padded rows. A local GPU check using real VideoUnmask observations and teacher weights exercised the TREE-128 and FLAT-512 attention probes at steps 10 and 20.

After pushing the fix to `master`, run this once on the HPC to retry the four arms from their own checkpoints. The separate checkout lets the two active trainers keep spawning evaluators with their original code.

```bash
cd /hpc/home/phi/rvalperga/chronotree
git fetch origin
fix="${PWD}_a2a_labels16k"
git worktree add --detach "$fix" origin/master

PYTHONPATH="$fix/src:$fix" .venv/bin/python "$fix/hpc/reader_students.py" \
  --site "$PWD/hpc/site_b200_4gpu.env" --h200-site "$PWD/hpc/site_h200_2gpu.env" \
  --code-root "$fix" --arms a2a_03 a2a_04 a2a_05 a2a_06 --router-fit-labels 16000 --resume --submit
```

Repeat only the Python command for subsequent retries, with `fix` set to the same checkout path. Use `--a2a` in place of `--arms ...` to apply the new default to all eligible allocations on resume. The launcher skips active and complete arms. Logs, checkpoints and W&B identities continue under their original names. For an already finished arm, use the standalone command below.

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

The standalone 16k results and separate W&B evaluation identity are under `checkpoint_evaluations/step_<step>_<sha-prefix>_labels16000/` beside the checkpoint. An existing complete result for that exact file and fitting protocol is reused.

## What took five hours in the step-2,000 TREE evaluation

The December 7 random-packet phase took 324.9 minutes for 200 episodes on four workers sharing one training B200. They accumulated 1,153.4 worker-minutes inside episodes. History selection accounted for 305.2 worker-minutes, observation updates for 225.8, episode startup for 84.5 and flow decoding for 4.1. Component timers cover selected regions of the program and are not an exhaustive partition of elapsed time.

A previous random-packet TREE evaluation took 20m18s for 160 episodes on four dedicated B200s with 16 workers. Normalized per episode, selection went from 18.7 to 91.6 seconds, observation updates from 34.1 to 67.7 seconds, and action decoding from 0.74 to 1.23 seconds. Both evaluated eight executed actions and eight flow steps. The earlier history budget was 128 and its timeout count was 39/160, compared to 512 and 78/200 in December. These runs differ in student, episode lengths, resources and history budget. To isolate contention, compare the same frozen checkpoint and episode IDs with four workers on one B200, once with training active and once with the GPU dedicated to evaluation. [Dedicated 160-episode run](https://wandb.ai/ricvalp/chronotree-routers/runs/4c2b216dd008b79f), [shared-GPU run](https://wandb.ai/ricvalp/chronotree/runs/c4f182317319d33d)

For a short timing comparison, the following replays validation episode 0 of each of the 16 tasks on a dedicated B200. Run it from the HPC checkout used for the original evaluation, while the named step-2,000 pair is still retained. The hard links pin those exact files before waiting for a GPU.

```bash
(
set -e
cd /hpc/home/phi/rvalperga/chronotree
p=runs/a2a_01/seed0/compact/router_rollouts/step_00002000
timing=$(mktemp -d "$PWD/runs/a2a_01_timing_XXXXXX")
ln "$p/best_router_5k/student.pt" "$timing/student.pt"
ln "$p/best_router_5k/router.pt" "$timing/router.pt"
.venv/bin/python - "$p/config.json" "$timing/config.json" <<'PY'
import json, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text())
cfg["evaluation"].update(episode_count=1, validation_episode_total=len(cfg["data"]["tasks"]))
Path(sys.argv[2]).write_text(json.dumps(cfg))
PY
srun --partition=aiq --gres=gpu:b200:1 --nodes=1 --ntasks=1 \
  --cpus-per-task=64 --cpu-bind=cores --mem=192G --time=02:00:00 \
  .venv/bin/python -u -m stmem.evaluation.parallel \
  --config "$timing/config.json" --checkpoint "$timing/student.pt" \
  --router-checkpoint "$timing/router.pt" --packet-selection random \
  --output "$timing/evaluation" --method TREE --split val --episode-count 1 \
  --num-gpus 1 --workers-per-gpu 4 --threads-per-worker 1 \
  --execute-actions 8 --budget 512 --video-cap 0
)
```

Compare the same 16 task/episode pairs in the two runs, using seconds per decision for history selection and the number of primitive commands to check episode length. The shorter panel assigns episodes to workers differently. Its total elapsed time also includes a larger fraction of worker startup.

### Inspect selection and timeouts on completed rollouts

The following command reads the episode traces on the login node. It shows mean time per replan for building the history index and preparing inputs, constructing candidate packets, and scoring candidates. It also groups timings by the number of historical leaves and counts observed successes that would finish after each proposed command cap.

```bash
p=runs/a2a_01/seed0/compact/router_rollouts/step_00002000
python3 scripts/inspect_rollout_timing.py "$p"/{random_packet,router_5k,router_10k} --caps 800 1000 1200
```

In the earlier 128-token random TREE panel, preparing the index and inputs used 460 ms of the 576 ms average selection time. Preparing proposals used another 112 ms. If index preparation also dominates at 512 tokens, the first optimization to test is retaining the indexed contents of completed history blocks across replans and rebuilding the evolving prefix. Verify identical selected node IDs and coverage at fixed seeds.

There are two limits. The benchmark requests 1,300 native control steps (about 65 simulated seconds at 20 Hz). RoboMME accounts for internal steps, so the archived TREE horizon timeouts contain 1,301 issued commands. Separately, a wall-clock watchdog interrupts an episode after 1,800 real seconds. None of the 960 episodes from the six archived 160-episode conditions hit that watchdog. A retrospective cap at command 1,200 would have preserved all 153 successes in those records and removed 5.38% of commands. At command 1,000 it would have removed 16.49% and cut off a genuine PatternLock success at command 1,168. These estimates concern recorded commands on the same validation seeds. They do not predict proportional wall-time savings.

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

With prepared centers, worker processes now plan the scratch TREE cut directly from the CPU geometry before encoding. The differentiable reductions still run on the GPU. Synthetic CPU tests check exact cut, metadata and gradient agreement against the former encoded-geometry path and cover the serial panel, retention and recovery behavior. A bounded real-data check on VideoUnmask used 109 historical frames and 3,488 causal leaves with a local student descended from the 140k teacher. The two candidate packets had finite gains of opposite sign.
