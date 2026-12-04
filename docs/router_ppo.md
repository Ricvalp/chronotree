# Preliminary router-only PPO experiment

This experiment asks whether direct task-success feedback can improve the memory
router beyond its supervised initialization. It is a separate, bounded pilot;
its implementation is not evidence that reinforcement learning improves this
policy. The default experiment starts from the 20k-step TREE regression router
trained with the expanded label dataset and keeps its exact compact student.

## What is trained

At a replanning decision the existing packet controller constructs its legal
candidate refinements. During collection, the router samples a packet choice
from a categorical distribution over the candidate scores. It records that
candidate pool, its observable features, the chosen action and its behavior
log-probability. Later choices see the context produced by earlier choices.

The actor retains the supervised router architecture and initialization. A small
critic, conditioned on the observable routing query, is trained alongside it.
Only the actor and critic receive gradients. The compact policy, action head,
point-cloud encoders, frozen CLIP model, task conditioning, action timing and
candidate-generation rules remain fixed. Neither the critic nor the actor is
given simulator object poses, task progress, future observations or expert
actions. The simulator supplies only the terminal success reward.

The training environment uses the official **training** split. Its deterministic
episode roster is drawn from the existing study's training pool, with reserved
and diagnostic episodes excluded. No validation or test outcome enters PPO.
The roster is task-balanced and fixed by update, slot and seed, independent of
worker completion order. Episodes may repeat in later rounds after their task's
pool has been traversed; 512 episodes does not mean 512 distinct configurations.

Every router choice in an episode receives undiscounted terminal return 1 for
success and 0 for task failure or environment timeout. There is no reward for
using a particular token, reducing flow-matching loss, or pressing a button.
Infrastructure errors abort collection rather than becoming negative rewards.
Incomplete episodes are retried with the same scene, seed and behavior actor;
already completed episode artifacts can be reused before that round's update.

| Setting | Default |
|---|---:|
| PPO rounds | 16 |
| Complete training episodes per round | 32, two per task |
| Total planned episodes | 512 |
| GPUs / persistent simulation workers | 4 B200 / 8 |
| History budget | 128 tokens |
| Predicted / executed action targets | 16 / 8 |
| Policy action frequency / FM integration steps | 10 Hz / 8 |
| Actor sampling temperature | 0.25 |
| Return discount | 1.0 |
| Adam learning rate | 0.00003 |
| PPO epochs / transition minibatch | 4 / 256 |
| Ratio clipping / value-loss coefficient | 0.2 / 0.5 |
| Entropy coefficient / target KL | 0.001 / 0.02 |
| Gradient-norm clipping | 0.5 |
| CPU allocation / host RAM / walltime | 64 / 128G / 6 hours |

Each round collects a complete batch under one immutable behavior version and
then updates the actor. This is synchronous PPO, not asynchronous learning and
not distributed data-parallel training. The learner shares an allocated GPU
with the otherwise idle actors during optimization. All stored behavior
likelihoods are checked against the actor before updating it.

The fixed student can still fail for reasons a router cannot fix. Sparse success
rewards can also make this small pilot noisy. Compare its final fixed endpoint
against the initial supervised router and a matched random controller; do not
interpret training success as held-out performance or select a checkpoint after
looking at its validation successes.

## Deploy without changing running jobs' source

First commit and push the implementation from the development checkout. The
launcher requires committed source and exports that revision for the job.
Its preparation hashes small checkpoints, manifests, the alignment record and
the frozen visual backbone; it does not regenerate labels, traverse the large
label inventory, or run a simulator on the login node.

If other jobs still depend on the main HPC checkout, use a separate detached
worktree. `git fetch` leaves their working files unchanged. Run this once on the
HPC, after the new commit is available on `origin/master`:

```bash
cd /hpc/home/phi/rvalperga/chronotree

git fetch origin
git worktree add --detach ../chronotree_router_ppo origin/master
```

The worktree is an additional checkout, not a new permanent branch. Do not remove
it while its exported runtime is in use. The original site file, environment,
dataset paths and experiment directories are reused; no new `.env` is needed.
If that worktree path already exists, use a fresh path and substitute it below.

Render the plan without submitting:

```bash
cd /hpc/home/phi/rvalperga/chronotree
STMEM_PPO_CODE="$PWD/../chronotree_router_ppo"

PYTHONPATH="$STMEM_PPO_CODE/src:$STMEM_PPO_CODE" \
  .venv/bin/python "$STMEM_PPO_CODE/hpc/router_ppo.py" \
  --site "$PWD/hpc/site_b200_4gpu.env" \
  --source-repo "$STMEM_PPO_CODE" \
  --name utility_router_std95k_tree_ppo \
  --checkpoint runs/utility_router_std95k/frozen/student.pt \
  --router-checkpoint \
    runs/utility_router_std95k_preferences_16k_20k/fits/tree_regression/step_00020000.pt \
  --study-manifest runs/utility_router_std95k/manifest.json \
  --config runs/utility_router_std95k/screening/policy_config.json \
  --reader TREE \
  --updates 16 --episodes-per-update 32 \
  --partition aiq --gpu-type b200 \
  --gpus 4 --workers-per-gpu 2 --cpus 64 --mem 128G \
  --walltime 06:00:00 \
  --dry-run
```

Inspect `hpc/generated/utility_router_std95k_tree_ppo/plan.json` and
`train_ppo.sbatch`. The request is one allocation with four **typed** B200s;
there is no `--exclusive` request. A known unhealthy node can be excluded using
`--exclude ainodeXX` on this initial command. Node exclusions and other plan
settings are immutable afterward; a changed launch configuration needs a fresh
name.

Submit the saved plan:

```bash
PYTHONPATH="$STMEM_PPO_CODE/src:$STMEM_PPO_CODE" \
  .venv/bin/python "$STMEM_PPO_CODE/hpc/router_ppo.py" \
  --site "$PWD/hpc/site_b200_4gpu.env" \
  --name utility_router_std95k_tree_ppo \
  --submit
```

The omitted flags come from the already saved plan. This submits **one training
job**, not three evaluation jobs. No experiment is submitted without `--submit`.
Six hours is an allocation limit, not a measured completion-time estimate. If the
pilot does not finish within one allocation, resume its remaining rounds.

If the main checkout is already updated and no old source-sensitive jobs are
using it, `.venv/bin/python hpc/router_ppo.py ...` works without a worktree or
`PYTHONPATH`; omit `--source-repo` in that case.

## Progress, outputs and resume

The parent run logs to W&B project **`chronotree-routers`**, job type `router-ppo`.
Simulation workers report through the parent rather than opening eight W&B runs.
Useful metrics include `rollout/success_rate`, `rollout/timeouts`,
`rollout/episodes_total`, `ppo/actor_loss`, `ppo/entropy`, PPO KL and clipping
diagnostics, and collection/update timings. Collection progress is also reported
while waiting for all 32 episodes; an optimizer round cannot complete until all
its episodes have completed. These are stochastic **training-pool** outcomes.

`compute/allocated_gpu_hours` currently counts coordinator walltime accumulated
through saved rounds times the allocated GPU count. It excludes startup and
unsaved work in failed attempts, so it is not complete Slurm GPU-hour accounting.
Use the scheduler's allocation records for total compute cost.

Files are under the main checkout:

```text
runs/utility_router_std95k_tree_ppo/
  manifest.json                    # immutable identities, defaults and training pool
  frozen/student.pt                # unchanged compact action policy
  frozen/initial_router.pt         # supervised router before PPO
  frozen/policy_config.json
  update_00000000.pt               # initial actor and critic
  update_00000001.pt ...            # one immutable checkpoint per completed round
  update_00000016.pt               # predeclared final endpoint
  last.pt                          # atomic copy of latest completed round
  progress.json                    # current collection progress
  metrics.jsonl                    # optimizer-round measurements
  actors/<session>/worker_000.log  # simulation worker errors/progress
  rollouts/update_*/episode_*.json # retained episode outcomes and trajectory hashes
  complete.json or partial.json    # completion/checkpoint-stop receipt

hpc/generated/utility_router_std95k_tree_ppo/
  plan.json
  train_ppo.submitted.json          # Slurm job ID
  logs/router_ppo_<job-id>.out
  logs/router_ppo_<job-id>.err
```

Raw per-episode transition tensors are stored temporarily as
`rollouts/update_*/episode_*.pt`. By default they are deleted only after that
round's checkpoint has been saved durably. The small JSON episode summaries,
trajectory hashes, metrics and model checkpoints remain. Incomplete rounds keep
their transition files so a resumed allocation can reuse already completed
episodes with the same behavior actor.

Check progress without submitting or loading the policies:

```bash
PYTHONPATH="$STMEM_PPO_CODE/src:$STMEM_PPO_CODE" \
  .venv/bin/python "$STMEM_PPO_CODE/hpc/router_ppo.py" \
  --site "$PWD/hpc/site_b200_4gpu.env" \
  --name utility_router_std95k_tree_ppo \
  --stage status

cat runs/utility_router_std95k_tree_ppo/progress.json
tail -n 3 runs/utility_router_std95k_tree_ppo/metrics.jsonl
```

For a graceful stop, replace `JOB_ID` with the ID from the submission receipt:

```bash
scancel --signal=USR1 --batch JOB_ID
```

Wait for the allocation to exit before restarting. The stop wrapper also requests
this stop three minutes before the Slurm time limit. A completed optimizer round
is checkpointed; an interrupted episode is restarted rather than pretending its
partial trajectory is complete. To continue the same fixed budget and W&B run:

```bash
PYTHONPATH="$STMEM_PPO_CODE/src:$STMEM_PPO_CODE" \
  .venv/bin/python "$STMEM_PPO_CODE/hpc/router_ppo.py" \
  --site "$PWD/hpc/site_b200_4gpu.env" \
  --name utility_router_std95k_tree_ppo \
  --resume --submit
```

`--resume` checks the saved submission ledger and avoids submitting a duplicate
while its original job is active. It does not extend the 16-round budget.

## Matched closed-loop comparison

Use the PPO-compatible evaluation implementation from this change. If the main
HPC checkout still contains older code, wait until its source-sensitive jobs
finish and update it before the commands below. Invoking a new worktree's
`hpc/evaluate.py` with an old main-checkout site file does not automatically
switch the evaluation runtime to the worktree.

After the 16-round PPO pilot completes, submit the initial learned router,
matched random packet selection, and the final PPO actor on the same 160
validation episodes. This uses the same fixed student, config, episode IDs,
policy seed, history budget and execution horizon. Learned evaluations are
greedy; PPO's stochastic collection temperature does not enter evaluation.

```bash
(
set -e
cd /hpc/home/phi/rvalperga/chronotree

campaign="utility_tree_ppo_160ep_$(date -u +%Y%m%dT%H%M%SZ)"
root="runs/utility_router_std95k_tree_ppo"

for variant in initial random ppo; do
  selection=learned
  router="$root/frozen/initial_router.pt"
  if [ "$variant" = random ]; then
    selection=random
  elif [ "$variant" = ppo ]; then
    router="$root/update_00000016.pt"
  fi

  .venv/bin/python hpc/evaluate.py \
    --site hpc/site_b200_4gpu.env \
    --checkpoint "$root/frozen/student.pt" \
    --config "$root/frozen/policy_config.json" \
    --name "${campaign}_${variant}" \
    --method TREE --router-checkpoint "$router" \
    --router-controller packet --router-selection "$selection" \
    --budget 128 --execute-actions 8 \
    --partition aiq --gpu-type b200 \
    --gpus 4 --workers-per-gpu 4 --cpus 64 --mem 128G \
    --walltime 06:00:00 --episode-count 10 --video-cap 10 \
    --wandb-project chronotree-routers \
    --submit
done
)
```

These are three independent evaluation allocations, four B200s each if all run
simultaneously. Reports and videos are saved under
`runs/evaluation/<campaign>_<variant>/`. Compare paired task/episode outcomes,
timeouts and uncertainty, not just three aggregate percentages. The final
checkpoint is specified in advance; there is no automatic validation-based
selection of a favorable PPO round.

For an independently declared FLAT pilot, use a fresh name such as
`utility_router_std95k_flat_ppo`, `--reader FLAT`, and initialize from
`runs/utility_router_std95k_preferences_16k_20k/fits/flat_preference/step_00020000.pt`.
All other settings can remain matched. Its evaluation must use `--method FLAT`
and the FLAT pilot's frozen inputs and final actor. Do not mix TREE and FLAT
router checkpoints or compare them using different student checkpoints.

## Verification and limits

The launcher has CPU-only synthetic tests for immutable source/input identity,
exact rollout budgets, source-checkout separation, resource rendering, Slurm
submission/resume ledgers, completion receipts and disabled-tracking rejection.
The PPO implementation also has CPU-safe invariants and synthetic actor/rollout
tests. These are implementation checks, not real simulator success results.

Manifest integration tests exercise the actual snapshot, configuration and
router-identity checks with miniature CPU fixtures. They verify that the 4k study
can supply the original training pool for a compatible 16k-label router, reject
changes to the frozen action/observation contract, reject synthetic or
revision-mismatched alignment evidence, and detect changed backbone weights and
frozen inputs. Only the external parent-study validation and miniature test
backbone identity are substituted. Preflight hashes the policy/router snapshots,
small metadata and visual backbone; no label arrays, hierarchy-cache payloads or
raw dataset are scanned for this PPO launch.

No GPU pilot, real PPO training or measured throughput result is claimed by this
document. The first allocation must establish GPU/simulator health, collection
time, memory use and whether behavior likelihood replay passes on actual data.
The default 512-episode pilot may or may not provide enough positive episodes to
improve the router; it provides a controlled first measurement of that question.

## Algorithm references

The clipped likelihood-ratio objective and repeated minibatch optimization come
from Schulman et al., [Proximal Policy Optimization Algorithms (2017)](https://arxiv.org/abs/1707.06347).
The [OpenAI Spinning Up PPO documentation](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
also describes PPO-Clip and using a KL threshold to stop overly large updates.
This pilot uses complete-episode Monte Carlo returns with discount 1 rather than
claiming to reproduce the paper's benchmark settings or its generalized
advantage-estimation setup.
