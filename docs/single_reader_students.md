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

## Frozen tokenizer at 128 and 512 history tokens

`a2a_07` (TREE) and `a2a_08` (FLAT) use 128 tokens. `a2a_09` (TREE) and `a2a_10` (FLAT) use 512. Each starts at student step zero from the selected 140k teacher, with its own training directory and W&B run. The two completed loader benchmarks favored 24 workers per rank with the packed cache. They measured input throughput for the 512-token models. The 128-token runs use the same setting.

Once this launcher is available on the HPC, run the following from the main checkout with `STMEM_CODE_ROOT` pointing to the checkout containing it.

```bash
PYTHONPATH="$STMEM_CODE_ROOT/src:$STMEM_CODE_ROOT" \
  .venv/bin/python "$STMEM_CODE_ROOT/hpc/reader_students.py" \
  --site "$PWD/hpc/site_b200_4gpu.env" --code-root "$STMEM_CODE_ROOT" \
  --arms a2a_07 a2a_08 a2a_09 a2a_10 \
  --packed-root /hpc/home/phi/rvalperga/data/chronotree-cache/frozen_140k_packed_v1 \
  --workers-per-rank 24 --steps 200000 --walltime 36:00:00 \
  --eval-every 10000 --eval-episodes 200 --submit
```

Each allocation requests two B200s on `aiq`. Every 10k updates the trainer saves a numbered checkpoint and starts a random-refinement evaluation for its own reader and token budget. If an earlier evaluation is active, it skips the new evaluation and still saves the checkpoint.

## Benchmark the frozen history reader

The frozen TREE and FLAT runs can gather immutable history columns from a read-only memory-mapped file per task. The operating system shares file pages across workers. The original HDF5 caches still supply current observations, text and causal decision roots. TREE uses the same random frontier and FLAT computes residuals over exactly the same unselected leaves. The sidecar is built from the existing frozen teacher cache and hierarchy. It requires additional disk space because it materializes HDF5 virtual columns.

After pushing the changes, run the following from the main checkout on the HPC. Create the worktree once so training allocations that already started can keep using their own revision.

```bash
cd /hpc/home/phi/rvalperga/chronotree
git fetch origin
export STMEM_CODE_ROOT="${PWD}_packed_reader"
git worktree add --detach "$STMEM_CODE_ROOT" origin/master
export PYTHONPATH="$STMEM_CODE_ROOT/src:$STMEM_CODE_ROOT"
packed=/hpc/home/phi/rvalperga/data/chronotree-cache/frozen_140k_packed_v1

.venv/bin/python "$STMEM_CODE_ROOT/hpc/benchmark_frozen_students.py" \
  --site hpc/site_b200_4gpu.env --packed-root "$packed" --submit
```

The launcher prints the job IDs and report paths. It builds the missing task shards first (up to four simultaneous one-B200 allocations on `aiq`, CPU conversion), then schedules two successive benchmark allocations with two B200s, 64 CPUs and 192 GiB each. Pass `--cpu-partition defq` if your account has CPU queue access to run the preparation jobs without reserving GPUs. The benchmarks still run on B200s. Each benchmark allocation replays HDF5 and packed arrays at 16 and 24 workers per rank with the same sample sequence and batch size. Each case warms up for 64 updates and measures 1,000. The benchmark includes data loading and pinned buffers. It makes no optimizer updates. Replace `--submit` with `--dry-run` to print the commands, `--estimate` to calculate the binary storage requirement, or `--status` to check cache preparation. Rerunning after a failed build schedules missing tasks and reuses committed episodes.

Read each printed report with the following command, setting `job` to the corresponding **benchmark** job ID.

```bash
jq -r '.status, (.cases[] | [.backend, .workers_per_rank, .seconds_per_update, .p95_rank_max_wait_seconds] | @tsv)' \
  "runs/benchmarks/frozen_reader_${job}.json"
```

Compare sustained `seconds_per_update` for the *same student* and check the sampled peak host memory and shared memory. The report verifies both ranks' final input tensors against the first case. Page caches stay warm across cases. If the packed reader wins, use it at the next checkpointed resume from the same shell. Use the best measured worker count separately for each student if they differ.

```bash
.venv/bin/python "$STMEM_CODE_ROOT/hpc/reader_students.py" \
  --site hpc/site_b200_4gpu.env --code-root "$STMEM_CODE_ROOT" \
  --arms a2a_01 a2a_02 --packed-root "$packed" --workers-per-rank 16 \
  --resume --submit
```

The existing allocation keeps its current reader until it ends. The launcher skips active and completed jobs. The switch is recorded in the attempt plan, training manifest and W&B summary. The saved training configuration and optimizer state carry over. These options apply to frozen-tokenizer arms.

## Measure descriptor delivery for trainable tokenizers

The four `a2a_03`–`a2a_06` students read the teacher's frozen, per-point CLIP descriptors and train the point-cloud tokenizer. To investigate their early stalls, run one diagnostic from the main HPC checkout.

```bash
mkdir -p hpc/logs
sbatch --parsable hpc/jobs/benchmark_live_descriptors.sbatch
```

The job requests two B200s for up to one hour. Using the rendered `hpc/generated/a2a_03/config.yaml`, it replays the first four microbatches on each rank of optimizer update 10. The real training sampler and batch packing determine the historical and current frame references, their order, and padding. It measures the production descriptor prefetcher and host-to-GPU copies. Geometry planning, model computation, optimization and rollouts are outside the timed interval.

The first pass reads the shared files under the node's existing page-cache conditions. The second pass reads the identical positions. If Slurm supplies writable disk-backed job scratch with sufficient space, the job also copies just the sampled FP16 ranges there, runs two passes, and verifies both ranks' complete output hashes. Site-provided scratch can be specified explicitly with `STMEM_BENCH_SCRATCH_ROOT`. The scratch sample packs gaps between source ranges and is freshly written, so this comparison includes data layout and page-cache effects. It does not isolate raw disk throughput. Copy time and bytes are reported separately. Temporary samples are removed on normal completion.

The report is `runs/benchmarks/live_descriptors_JOBID.json`. Look at `cases[].seconds` (slower rank), `cases[].logical_GB_per_second` (both ranks combined), and `scratch.status`. Compare the first and repeat shared passes, then the repeat shared and scratch passes. Use an end-to-end training measurement to establish the eventual optimizer-step speedup. The shared/scratch byte comparison was verified locally using two CPU processes and two real VideoUnmask demonstrations. B200 timing comes from the HPC job.

### Measure the training benefit of a full node-local copy

The two-B200 replay on the HPC took 39.19 seconds for the initial shared read, 1.01 seconds for the repeat, and 0.66 seconds for the verified local repeat. The full descriptor files used by `a2a_03` occupied 758.2 GiB. The node had 1.7 TiB available on `/tmp` at that time. The following pilot checks available space again on its assigned node.

```bash
cd /hpc/home/phi/rvalperga/chronotree
mkdir -p hpc/logs
sbatch --parsable hpc/jobs/benchmark_live_training.sbatch
```

One six-hour allocation requests two B200s, 64 CPUs and 192 GiB of RAM. Both runs use the `a2a_03` training recipe and start from the same selected teacher with the same seed, fresh optimizer, and original 200k-step learning-rate schedule. The shared-storage run performs 12 actual optimizer updates. The job then copies all configured descriptor files to a private node-local directory, verifies the copies by checksum and runs the same 12 updates again with the staged files. Geometry and teacher weights stay on the original storage. Both cases disable rollouts, attention probes, W&B and best-loss checkpointing for the timing comparison. Benchmark outputs and endpoint checkpoints stay under `runs/benchmarks/live_training_JOBID/`. The exit handler cleans up the pilot's temporary local copy. The space check requires the cache to fit while leaving 10% of the local filesystem's capacity free.

`report.json` contains training-process wall times, copy and verification time, times for both ranks summarized by their maximum, and paired per-step losses. `comparison.subsequent_speedup` compares mean step times for updates 3–12. `comparison.break_even_updates` estimates how many updates would recover staging time if the measured savings continued. A null value means the staged run had no measured per-update saving in that window. Both cases inherit the OS page cache and the staged files have just been read back for verification. A longer run can show how the advantage changes as the shared cache warms.

## Training diagnostics and checkpoint evaluation

Every ten optimizer updates the target-free attention probe uses fixed demonstration decisions and a fixed random frontier in the student's own reader family. In W&B, `attention/mass_history` is the fraction of decoder cross-attention on history. `attention/entropy_history_visual` measures how that mass is spread across historical visual tokens. `attention/entropy_all` covers the entire decoder context. The best-of-four arm uses a deployable random TREE frontier for this diagnostic. The probe and the training candidate comparison answer different questions.

### During student training

Every 2,000 optimizer steps the trainer attempts one asynchronous 200-episode validation with random refinement packets. It uses four simulator workers on the first training GPU. If a rollout is still active, the trainer skips the new evaluation boundary. Both training ranks continue. The evaluation uses the student's reader family and budget, eight executed targets and the fixed validation roster. It constructs the same candidate packets as the learned router and draws a random choice. This path requires no labels or fitted router weights.

The original training W&B run logs `rollout/random_packet_success_rate` and `rollout/random_packet_macro_success` against `rollout/checkpoint_step`. The two can differ because 200 episodes across 16 tasks allocate either 12 or 13 per task. The random-packet result is available under `rollouts/random_packet/step_<step>/` beside the checkpoints. The trainer saves `last.pt`, `best_loss.pt`, the best random-rollout checkpoint in `rollouts/random_packet/best_rollout.pt` and immutable numbered checkpoints every 10k updates.

### Run the four trainable-tokenizer jobs with node-local CLIP descriptors

HPC pilot **93912** measured the TREE student with 512 history tokens on two B200s. Across optimizer updates 3–12, shared storage took **17.85 s/update** and verified local descriptors took **6.34 s/update**. Copying and verifying the cache took **42.3 minutes**. At the observed saving of **11.51 s/update**, staging pays back after about **221 updates**, roughly **66 minutes from job start**. The largest absolute difference in the two runs' paired training losses was 0.00054. This short pilot measured one reader and node, with monitoring disabled. FLAT, H200 throughput and sustained training with rollouts need production measurements.

After pushing the launcher update, run this from the main HPC checkout.

```bash
cd /hpc/home/phi/rvalperga/chronotree
git pull --ff-only origin master
PYTHONPATH="$PWD/src:$PWD" .venv/bin/python hpc/reader_students.py \
  --arms a2a_03 a2a_04 a2a_05 a2a_06 \
  --stage-features /tmp --resume --submit
```

Jobs 03–04 request two B200s and jobs 05–06 request two H200s, each for 36 hours with a 200k-update training target. The launcher resumes from `last.pt`, starts at step zero after an empty attempt, and reports a missing checkpoint if training artifacts already exist. Active and completed arms are skipped. The compute node checks its actual scratch capacity. Overlapping jobs of the same user on the same node can read one verified copy. The last job to exit normally releases the local copy. To check the sustained benefit, compare the mean of `step_seconds_max_rank` over a few hundred updates in the student’s `metrics.jsonl`, with rollout activity identified separately.

### Evaluate saved checkpoints on dedicated GPUs

The standalone sweep visits `step_*.pt` snapshots in increasing student-step order. For each frozen student it generates 16,000 matched candidate labels from fitting demonstrations, accounting for negative and zero gains. One 10,000-update router fit supplies both the 5k and 10k endpoints. Each endpoint gets the same student, 200 official validation episodes, execution settings and packet proposals. A rerun visits newly saved checkpoints and reuses completed compatible work.

Submit these commands from the **main** HPC checkout with `STMEM_CODE_ROOT` pointing to the new worktree. Each array evaluates one student at a time on four dedicated B200s with four simulation workers per GPU. Each allocation requests 64 CPUs, 192 GB of host RAM and 36 hours. The router fit uses one GPU, and each rollout phase distributes its episodes across all four GPUs.

```bash
cd /hpc/home/phi/rvalperga/chronotree
export STMEM_CODE_ROOT="${PWD}_a2a_random_only"

# Evaluate the two earlier students, filling in missing random baselines.
sbatch --array=0-1%1 "$STMEM_CODE_ROOT/hpc/jobs/evaluate_student_routers.sbatch" \
  --include-random runs/{a2a_01,a2a_02}/seed0/compact

# When the resumed students have numbered checkpoints, use their training baselines.
sbatch --array=0-3%1 "$STMEM_CODE_ROOT/hpc/jobs/evaluate_student_routers.sbatch" \
  runs/{a2a_03,a2a_04,a2a_05,a2a_06}/seed0/compact
```

Each array has its own concurrency limit. To cap the combined allocation at four GPUs, submit the second array after the first finishes. For a single student, omit `--array` and pass one directory. Slurm output goes to `hpc/logs/a2a_router_eval_<array>_<index>.{out,err}`. Submit again after a walltime interruption or when more numbered snapshots have arrived.

The Slurm sweep defaults to the `chronotree-routers` W&B project and honors an exported `WANDB_PROJECT`. It produces one evaluation run per student across checkpoints, named for example `a2a_01-router-sweep`. It uses `rollout/checkpoint_step` for the 5k, 10k and available random results. Success-rate metrics are fractions of episodes, and macro success gives each task equal weight. The sweep imports a completed matching training random result when available. With the default options it leaves random missing for a checkpoint whose training-time evaluation was skipped. Add `--include-random` to fill those gaps using the same seeds. On disk, sweep outputs and W&B tracking information are under `router_sweep/` in each student's compact directory. The W&B URL is in `tracking.json`. The two receipts, `best_router_5k.json` and `best_router_10k.json`, give the paths to the winning router and its student weights.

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

In the earlier 128-token random TREE panel, preparing the index and inputs used 460 ms of the 576 ms average selection time. Preparing proposals used another 112 ms. In the 512-token step-2,000 TREE panel the largest measured cost was constructing candidate packets. The three phases each evaluated the same 200 episodes.

| Selection, mean seconds per replan | Random | 5k router | 10k router |
|---|---:|---:|---:|
| Index and input preparation | 0.689 | 0.688 | 0.692 |
| Candidate proposals | 1.195 | 1.223 | 1.215 |
| Scoring | 0.001 | 0.390 | 0.380 |
| Total selection | 1.926 | 2.355 | 2.341 |

Profile candidate packet construction first at 512 tokens. The online controller constructs complete alternatives including intermediate frontiers before choosing one. A possible optimization is to score the same candidate regions and materialize the chosen frontier lazily. Verify identical candidate ordering, tie resolution, selected node IDs and leaf coverage for the same seeds before comparing rollout speed.

There are two limits. The benchmark requests 1,300 native control steps (about 65 simulated seconds at 20 Hz). RoboMME accounts for internal steps, so the archived TREE horizon timeouts contain 1,301 issued commands. Separately, a wall-clock watchdog interrupts an episode after 1,800 real seconds. None of the 960 episodes from the six archived 160-episode conditions hit that watchdog. A retrospective cap at command 1,200 would have preserved all 153 successes in those records and removed 5.38% of commands. At command 1,000 it would have removed 16.49% and cut off a genuine PatternLock success at command 1,168. These estimates concern recorded commands on the same validation seeds. They do not predict proportional wall-time savings.

In the 512-token panel, a cap at 1,200 commands retained all 20 random, 24 router-5k and 26 router-10k successes. A cap at 1,000 lost one random success, and 800 lost two random, two router-5k and one router-10k successes. Across all three phases zero episodes hit the wall watchdog, and all observed successes finished within ten real minutes.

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

The six-run launcher test checks each Slurm script, including its GPU model, walltime, two distributed ranks, reader, budget and step-zero initialization. Synthetic training checks compare both trainable readers against the teacher before the first update, then verify that the visual projection and decoder change while text weights and action normalization stay fixed. A separate two-rank Gloo check exercises the FLAT training entry point. Rollout tests exercise seeded TREE and FLAT random-packet parity, the training evaluator’s busy-cycle skip, the offline sweep’s checkpoint recovery and best-pair retention. Cluster throughput and walltime to 200k updates remain unmeasured for these six runs.

The frozen arms read selected records from the existing hierarchy. FLAT limits candidate ranking to the top feasible budget, and repeated accesses reuse the episode index. Best-of-four reads the union of candidate nodes once. The scratch arm reads complete prepared sensor arrays in bulk and uses differentiable reductions for the chosen regions. Snapshot promotion uses hard links on supporting filesystems to avoid serializing identical weights multiple times.

With prepared centers, worker processes now plan the scratch TREE cut directly from the CPU geometry before encoding. The differentiable reductions still run on the GPU. Synthetic CPU tests check exact cut, metadata and gradient agreement against the former encoded-geometry path and cover checkpoint retention and recovery behavior. A bounded real-data check on VideoUnmask used 109 historical frames and 3,488 causal leaves with a local student descended from the 140k teacher. The two candidate packets had finite gains of opposite sign.
