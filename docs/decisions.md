# Implementation decisions — 17 October 2026

## 17 November: isolate within-context preference fitting

The copied real S_STD95k distribution report enables a CPU audit of equal-cost
alternatives within fixed routing contexts. The audit uses discovery-selected
choices and independent confirmation outcomes; tied/all-negative contexts stay
in primary denominators. On the 128-state development panel, packet choice beats
uniform random candidate selection in confirmation loss for both readers, with
episode intervals above zero. This is evidence for available offline utility,
not successful prediction by a router or improved simulator success.

Add a fresh TREE/FLAT × regression/preference comparison on existing packet
labels. Both objectives use exactly the same label-blind within-context pairs
and model initialization. A step-addressed sampler makes evaluation RNG and
resumption irrelevant to exposure. Preference uses signed pair ordering, with
an explicit numerical tolerance of 0.0001; no confidence claim or use of
confirmation labels for fitting. A separately named regression arm controls for
the changed sampling distribution relative to the earlier pilot.

The comparison records old-runtime verification and freezes the new committed
source; it does not mutate old manifests or bypass their source checks.
Existing full-route measurement code now also accepts the four explicit
regression/preference method names and compares them against matched controls.
The same causal controller, exact coverage, budget and read-time features are
used. No teacher architecture or tensor shape changes are involved.

The real CPU audit ran locally from the hash-verified export. Router fitting,
full-route GPU inference and Slurm submission remain unrun locally. See
[the runnable workflow](utility_router_preferences.md).

## 16 November: expand router validation and inspect candidate-gain tails

At the user's request, expand the S_STD95k router comparison to ten official
validation episodes per task for all seven existing learned/random/UNIFORM
selectors. A separate `--eval-name` preserves the original two-episode plans;
the training pilot, selected weights, B128, packet controller, eight executed
targets and eight integration steps stay fixed. The resulting 160 episodes per
selector include the earlier IDs 0 and 1, so this is an expanded evaluation,
not an independent replication. The seven jobs request typed B200s on `aiq`
through the existing pilot resources. No new student/router fitting or reserved
test-seed selection is included.

Add CPU-only descriptive plots from the existing validated label transactions.
Use all proposed candidates and both independent noise banks; keep fitting and
development partitions, TREE/FLAT readers, first-move and completed-packet effects
separate. Raw expert-FM loss reduction is the pilot's supervision target; packet
gain per token is an additional diagnostic, not the original fitted target and
not a measurement of intermediate packet marginals. Tail concentration and
discovery-selected confirmation effects address whether rare large gains persist
under fresh noise. Do not infer a power law from a log-log plot or independent
sample size from correlated candidates/draws.

The production pilot labels are absent locally. Verification uses synthetic CPU
fixtures, and the real distribution report must be generated on the HPC using
the documented command. No production results or Slurm submissions are claimed
by this implementation. See [the expanded evaluation](utility_router_pilot.md)
and [gain-distribution analysis](utility_gain_distribution.md).

## 11 November: preserve empty causal histories in utility samplers

Audit job 72962 exposed `IndexedArchive.flat_arrays` inferring float64 for an
empty selection mask. Specify `bool` for that mask and `int64` for group-index
and remaining-count arrays, including empty arrays. A valid zero-leaf history
continues to produce exactly zero history records and no refinement moves.
Keep these examples in all three recipes; do not fabricate a residual or
replace a missing history with current/future observations. Nonempty selection
and residual reduction order are unchanged.

Do not rewrite the failed study's source-bound manifest or resume into its
nonempty audit output. Reprepare the small utility panel under a fresh study
name using the same immutable teacher/leaf/hierarchy caches, then render fresh
student plans and repeat the audit/smoke checks. An isolated checkout lets the
running teacher retain its original source and checkpoint provenance. This is
a consumer repair, so it requires no raw-data or teacher-cache reconstruction.

## 10 November: matched students and refinement utility

Implement revision 2 of the utility addendum as an opt-in study. Preserve the
accepted 104,110-step teacher, existing encoded/hierarchy caches and immutable
90k S0. The three primary students use a common retained episode pool and fresh
100k optimization from teacher weights, following the user's amendment to the
initially specified 30k schedule. Exclude whole diagnostic episodes and
the full router-validation partition. Derive FM noise/time from global example
position in a stream independent of context construction. Keep S_STD's original
context selection unchanged; use a shared constructor for full local/packet
routes, every integer prefix and matched structural fallbacks in S_STAGE/PACKET.

The amended schedule retains LR 1e-4, 1k warmup and cosine decay to 1e-5, with
the floor now reached at 100k. Save rolling recovery checkpoints every 1k and
numbered snapshots every 5k, including 100k. The latter is the predeclared primary
endpoint; earlier snapshots, including 15k and 30k, are development-only.
Three arms total 300k updates/38.4 million example exposures. Pin these settings
in the panel protocol and student provenance. New source/schedule identities
require fresh named plans; never rewrite queued jobs or silently reinterpret a
recorded 30k endpoint. This is a requested experiment change, not measured
evidence of improved convergence.

Freeze candidate backgrounds and supports before evaluating losses. Preserve
exact TREE and FLAT residual coverage, causal partial blocks and actual positive
token costs. The unrestricted one-move audit is separate from packet eligibility.
Measure raw expert FM and teacher disagreement from one shared prediction;
discovery selects and independent confirmation evaluates the unchanged tie set.
Teacher predictions are reusable across students only under an identical
evidence/draw/precision identity. Compact measurements remain checkpoint-specific.

Use FP32 with TF32 disabled for frozen utility diagnostics. The bounded real
BF16 pilot showed serial/batched expert-loss differences up to 3.30e-4, and
FP32/BF16 differences up to 2.87e-3, above the configured 1e-6 gain deadband.
This is a numerical-control decision, not selection based on favorable gains.
Student optimization retains the existing BF16 policy. Do not silently change
the original terminal/unavailable-action convention.

The local cache covers only VideoUnmask episode 0. Its explicitly diagnostic
manifest has no production training pool. It can validate code and timing but
cannot replace the multi-task smoke, 4,096-context production audit, 256-state
panel, or three 100k jobs. Reports show missing arms and qualified H1–H8 findings.
Generated paths use pure Gaussian noise and eight Euler steps; FK paths alone
are not closed-loop success. Conditional rehearsal and router/adaptation branches
remain separately activated, with implementation readiness reported honestly.
See [the study workflow](refinement_utility_pilot.md) for commands and evidence.

The cache compatibility exception names only the two new runtime consumer
modules. An exact audit of the preceding checkpoint-cadence helpers preserves
the recorded cache-content fingerprint; encoder, aggregation, alignment and
normalization code remains protected. Unknown files still invalidate it.

## 4 November: fixed-label longer-fit diagnostic

The user requested longer fitting after TREE/velocity validation loss remained
about 10.37 and candidate ordering agreement reached only 50.15% at 5k updates.
All four initial router runs showed similarly weak held-out ranking (50–52%).
The separate `hpc/overfit_router.py` diagnostic continues the immutable initial
5k checkpoint to 100k total updates on exactly the existing initial shards.
It preserves optimizer state/hyperparameters, target scaling, RNG and the
episode split, and creates separate outputs/W&B identity in the user-requested
`chronotree-routers` project, overriding the site project's setting. It does not regenerate
labels or modify the original matched experiment.

Opt-in `training.router_diagnostics` reports full fitting-set loss/ranking and
unchanged held-out metrics before further updates and every diagnostic interval.
Zero and signed-training-median predictors give fixed reference losses. Evaluation
passes are read-only and do not consume training RNG. No encoder, decoder,
context schema or action timing changes are involved. See
[router_overfit_hpc.md](router_overfit_hpc.md) for commands and interpretation.

## 4 November: velocity versus final-action router supervision

The user authorized a matched four-scorer ablation: TREE and FLAT with velocity
gains, and TREE and FLAT with final denoised-action gains. Both objectives share
the frozen teacher/compact policies, initial decision/context/candidate schedule,
Gaussian seeds, episode partition, budgets and optimizer exposure. Final actions
use identical unmasked Gaussian initializations and Euler steps for teacher and
compact predictions; normalized final outputs are compared with expert-validity
masks. No expert target or future observation enters a router. Eight label
integration steps are the default; four is an explicit named alternative and
does not change closed-loop evaluation's saved integration setting.

The combined label worker uses the action-only decision catalogue and persisted
causal hierarchy, removes quadratic decision reconstruction/flat eligibility
scans, batches compact before/after inference, and shares teacher work across
readers. Whole teacher histories are never truncated to fit a batch. In-flight
and active-batch payloads are byte-bounded separately, with oversized histories
alone. Four independent one-GPU shards replace distributed gradient training.
Every output has its own lock, atomic completion, committed context IDs and
source/objective/dependency identity. Initial and refresh outputs are immutable.

Scorers keep FP32 features/gains resident on one device, preserve batch 256,
signed Smooth L1 regression and CPU sampling RNG, and validate in bounded
batches. Refresh uses each objective's own frozen initial scorer; four matched
scorers receive 5k initial and 10k total updates. The launcher freezes the
user-designated compact checkpoint with an honest adoption record, without
claiming an unperformed matched-validation checkpoint selection.

Five exact runtime consumers (`gain_labels.py`, `routers.py`, `label_data.py`,
`label_objectives.py`, `label_experiment.py`) are excluded from encoded-leaf
identity after auditing that cache construction does not import them. The
protected-source baseline was recomputed with these exclusions and remains
bound to the original encoded-content revision. This preserves existing leaf
and derived hierarchy caches; changes to encoder, alignment, geometry,
aggregation or policy definitions still invalidate their scientific identities.
Full source and label/objective provenance are recorded independently.

Measured checks: 308 focused CPU tests passed, including both gain objectives,
causal/reference parity, independent shards, exact episode partitions, interrupted
output recovery, spawned workers and all four scorer refresh/resume paths. The
actual RTX 5000 Ada passed the device doctor in all three precisions; a bounded
synthetic CUDA check matched eight batched/serial gain vectors at eight Euler
steps and completed one router optimizer update. These are diagnostics, not
real-data learning or H200 throughput measurements. No Slurm job was submitted.
The architecture layers and causal context boundary are unchanged; regenerated
diagram provenance records the audited consumer-only cache migration.

## Earlier decisions

1. **Unified pinned environment.** Core uses Torch 2.9.1 CUDA12.8, Python3.11,
   NumPy1.26.4; the simulator extra pins the requested benchmark/fork and
   torchvision0.24.1. NumPy2 was incompatible with the pinned simulator, so it
   was removed before the real checks. A separate policy service is unnecessary
   in the verified environment. `uv.lock` captures the exact dependency graph.

2. **Measured hardware differs from the brief.** The available device is RTX5000
   Ada32GB, capability8.9, driver580.159.04. A5000/H200/B200 are documented targets,
   not measured machines. The historical profile name `a5000_debug` is retained,
   but actual device identity appears in doctor evidence. Debug width64 keeps
   tests small; scientific width256 is unchanged.

3. **Alignment is post-action.** Two VideoUnmask episodes replayed with exact
   nonterminal qpos agreement after each stored command. The automatic initial
   execution command is consumed by reset. Terminal wrapper extra steps explain
   terminal-only differences. No per-sample nearest-pose offset is used.
   Conditioning actions and initial reset commands stay unavailable. Source-local
   recorded-frame time is used because “NO RECORD” gaps prevent claiming physical
   continuity. See data_contract.md and its measured evidence.

4. **Deterministic evidence hierarchy.** Spatial balanced binary splits inside
   visual blocks, temporal splits inside robot-event blocks, and binary-counter
   merges across completed blocks. Temporary prefix trees are re-encoded only
   from available frames and replaced on completion. Every valid leaf has mass1.
   Parents aggregate FP32 latent sums before nonlinear adapters. Flat residuals
   exclude selected leaves and refill zero-cost singleton replacements.

5. **Compact policy is genuinely shared.** Tree and flat use one frozen encoder,
   one metadata schema, one compact decoder/normalizer, matched scorer capacity,
   and equal context-mixture weights at each training budget. No method ID or
   expert/noisy action enters routing. The full reference only cross-attends from
   action queries, so its historical attention cost is linear in leaf count.

6. **Precision and caching.** Teacher gradients use tested BF16 (FP16+GradScaler
   fallback, then FP32). Frozen cache and online evidence encoding use FP32 to
   maintain numerical parity; online read-adapter/decoder uses tested autocast.
   Geometry, distances, sums/counts, normalization and losses remain FP32.
   Frozen keys are prepared in batches before CPU heap traversal; key construction,
   full archive scans, transfer and storage costs are counted. No GPU key-network
   call is hidden inside an individual tree split.

7. **Explicit simple training implementation.** Variable-length teacher samples
   use microbatch1, block gradient checkpointing and gradient accumulation.
   Task-balanced global sample positions are partitioned across ranks without
   sampler padding. Length buckets only order samples; they do not shorten history.
   Empty-history branches require DDP dynamic unused-parameter detection. CPU2rank
   stop/resume exactly reproduced uninterrupted weights. FP16 skipped steps retry
   the same optimizer-step position without advancing the scheduler; eight repeated
   overflows fail with an explicit FP32 diagnostic suggestion.

8. **Limited action-utility supervision.** Initial16k and refresh8k contexts per
   reader, up to four moves each. Budgets cross early/middle/late strata rather
   than being coupled to them. Zero-cost flat moves are normalized without division.
   One teacher/noise/time sample is reused before/after every candidate move.
   Gain scaling is fitted on scorer-training episodes and retained on refresh.
   These are conditional diagnostics, not unseen-policy-episode generalization.

9. **Storage and durability.** Task-level HDF5 cache shards avoid millions of
   files and full-dataset replication in workers. Cache identity includes code,
   teacher, preprocessing, data/alignment and prefix contracts. Changing source
   content conservatively invalidates caches, including semantically neutral edits.
   Checkpoints contain optimizer/scheduler/scaler/RNG/sample position; one writer
   uses atomic replacement and retains a previous known-good checkpoint. Selected
   checkpoints require immutable validation-selection records outside synthetic
   smoke runs. A partial stage exits nonzero and removes stale completion markers.

10. **Evidence boundaries.** Real expert replay success verifies protocol, not
    learned-policy performance. The two-update real model's short rollout timed
    out as expected and has no useful-control claim. Synthetic cycles validate
    plumbing only. No full download, long training, real Slurm submission, official
    test evaluation, or architecture sweep was launched.

11. **Deliberately limited first implementation.** CPU Python traversal and a
    complete flat scan are measured honestly; there is no ANN/custom CUDA/FP8.
    Process RSS and GPU peak allocation are recorded separately from logical
    payload counters; GPU allocation excludes driver and external library memory.
    Full-scale throughput, long-run learning and H200/B200 rendering remain to be
    measured. The main contribution is the experimental memory interface, with
    no claim of first hierarchical memory or an exact pooled-attention theorem.

12. **Checkpoint-only action visualization (19 October follow-up).** Teacher,
    compact and Perceiver training refresh at most two fixed training examples
    in the existing W&B run. Select the first available decision at least two
    action chunks into execution, or the first valid decision for short episodes;
    selection never ranks policy outputs. Compact previews use the declared
    UNIFORM reader, so no untrained router is presented as learned retrieval.
    Full causal evidence is retained; only the displayed current cloud is capped.
    Fixed noise, target-free inference inputs, restored RNG/modes and rank-zero
    unwrapped inference isolate this diagnostic from optimization. Evidence is
    FP32 as in deployment; decoder autocast matches the run's precision.
    Pinned Panda forward kinematics projects commanded joints into world TCP
    positions, with deployment clipping explicitly recorded alongside raw actions.
    The observed TCP validates the coordinate frame before any scene is emitted.
    Paths are command targets, not simulated trajectories or success measures;
    gripper/joint details remain in tables. Synthetic unphysical states and
    official evaluation without expert targets do not receive these comparisons.
    Partial-stop saves skip visualization; per-event costs and the final loop
    wall time including diagnostics are logged. See
    [evidence/wandb_scenes.json](evidence/wandb_scenes.json) for measured checks.

13. **CPU task-parallel preparation (19 October follow-up).** Spawn one process
    per active task, each opening its own HDF5 files; cap concurrency by requested
    workers, selected task count and the CPU allocation/affinity. Default to one
    Torch/native-library thread per worker. A GPU-only queue may allocate one GPU,
    but preprocessing remains on CPU. Frame geometry, numeric chronology, causal
    action masks and unresolved alignment metadata are unchanged. No episode
    sharding, shared HDF5 writer or CUDA context is introduced.

    A completed task is published by atomic replacement under an exclusive
    per-output OS lock. Workers stop on parent interruption or peer failure;
    cancellation is deferred across child startup so every live writer can be
    joined. Readers exclude partial files. Optional reuse freshly hashes raw
    inputs and checks the exact configuration, episode set, array layouts and
    chronology metadata. It does not scan all prepared payloads for bit rot;
    interrupted tasks restart from their beginning. Legacy download manifests
    without extracted-file digests remain usable, with an explicit unverified
    download-manifest integrity event; fresh hashes alone do not establish archive
    membership. Current download manifests retain their SHA256 integrity check.

    The parent emits serialized JSON progress, including hashing and per-task
    conversion ETA. Local synthetic parallel parity/timing and a bounded real
    two-episode check are recorded in
    [evidence/parallel_preparation.json](evidence/parallel_preparation.json).
    These are not full-data/HPC throughput estimates. No data download, long run
    or Slurm submission was performed for this follow-up.

14. **Offline inspection of exact encoder structure (19 October follow-up).**
    A CPU diagnostic exports standalone HTML and JSON for one selected prepared
    episode/decision. Optional trace callbacks capture actual FPS centers,
    capped neighbor indices, masks and normalized Gaussian weights from the
    existing forward calculation. The standard streaming builder constructs
    the complete source/modality-separated binary archive. Point-level detail
    is limited to the last requested blocks per source plus the separate current
    observation; the full historical hierarchy retains exact leaf coverage.
    Pending execution evidence is explicitly marked and never merged as a
    completed block. Display time offsets change no model inputs or graph edges.

    Verified alignment and preprocessing checks are reused. Only a completed
    selected task file is opened; it is hashed for provenance. Input/output
    aliasing is rejected so an adjacent JSON cannot overwrite alignment or a
    checkpoint. No loader, training schedule, action targets, retrieval policy,
    or scientific preprocessing is changed. Default exports explicitly use
    initial configured bandwidths; an optional compatible trusted checkpoint
    supplies learned parameters. CPU distance ties may differ across devices.

    Plotly is an optional locked extra and is embedded into each HTML alongside
    the data. Browser tests run with external networking blocked. Synthetic
    invariants and bounded real-data exports are recorded in
    [evidence/encoder_visualization.json](evidence/encoder_visualization.json).
    They establish inspectability and forward/gradient parity, not learned
    representation quality or manipulation success.

15. **Action-only training startup (19 October follow-up).** A user-reported
    H200 job spent approximately 26 minutes before writing its training manifest.
    Source inspection found two full-episode scans, including unnecessary visual
    payload reads, to build the decision index and fit action normalization.
    Startup now makes one pass over source/action arrays, retaining only the
    candidate index and small FP64 action moments. It checks visual array headers
    without reading/decompressing the point-cloud, point-mask or proprioception
    payloads. This requires neither data re-preparation nor a persistent cache.

    A candidate is usable exactly when its immediate aligned command has seven
    available joint components; canonical chunk continuity masks prevent a later
    command from rescuing a gap. Normalization still includes every finite valid
    execution action component once, in the same episode order, including partial
    commands. It excludes conditioning actions and does not count overlapping
    chunks. Data identity, alignment verification, sampling order, model and
    optimizer configuration are unchanged, preserving checkpoint compatibility.

    Startup emits bounded per-task progress and measured durations. Policy
    training additionally logs its first completed update per attempt; pre-update
    duration metrics use the validated resume step rather than claiming an
    optimizer update occurred. No extra inference or inner-example synchronization
    is introduced. Full-size HPC startup/throughput remains unmeasured after the
    fix; the bounded local comparison and correctness checks are recorded in
    [evidence/training_startup.json](evidence/training_startup.json).

16. **Runtime training diagnostics (19 October follow-up).** A further report of
    an hour without metrics from the original job cannot distinguish a slow
    update from a stalled operation. `--log-every` overrides scalar cadence for
    policy/router training and the HPC planner without mutating scientific
    configuration or resume provenance. Router held-out validation keeps its
    original cadence, so additional scalar rows do not add validation passes.
    Planner identity excludes only validated logging override pairs; generated
    commands retain them, and effective settings are recorded as runtime metadata.

    Optional `--progress-every-seconds` policy heartbeats report the host phase,
    per-rank example counters and completed/in-progress optimizer steps to stdout
    and `progress.jsonl`. A rank-zero background thread reads Python scalar
    snapshots and monotonic clocks only. It does not query CUDA, synchronize
    tensors, use RNGs, run inference or call W&B. Completed-update W&B rows add
    latest-update wall time and sample-loading time; heartbeat phase times are
    host observations, not kernel profiling. Checkpoint and preview costs are
    excluded from latest-update time and remain in cumulative throughput.

    Bounded CPU tests compare complete model, optimizer, scheduler, scaler,
    sampler and RNG states across different logging frequencies and across
    stop/resume. They also cover heartbeats while the main thread is blocked,
    exception cleanup, nonprimary ranks and dry-run planner propagation. These
    checks establish diagnostic correctness, not full-data H200 throughput.

17. **Sampling-cycle diagnosis (20 October follow-up).** Read-only W&B history
    from real teacher run `1919882fa3ac237d` confirms synchronized 16-update
    cycles in loss and duration. The existing implementation shuffles each
    task's candidates, sorts consecutive groups of 32 by execution decision
    index, and round-robins through 16 tasks. An effective batch of 32 consumes
    two decisions per task, synchronizing all tasks' short-to-long ramps over
    16 optimizer updates. This is an unintended curriculum produced by the
    initial length-bucketing choice, not a useful padding optimization for
    microbatch-one training.

    Timing correlates with per-update history-leaf counts at 0.9981. The loss
    normalization is by valid action dimensions, not history length; batch
    episode-stage/target/context composition provides a supported common cause
    for the observed loss cycle, without claiming its components have been
    causally isolated. Smooth LR warmup has no 16-update reset; checkpoint and
    scalar-reporting work are outside `step_seconds`.

    A synthetic metadata-only control with `length_bucket_size: 1` removes
    the periodic ordering while preserving candidate coverage and task balance.
    No sampler/configuration modification or training intervention was applied
    during this investigation. Such a change must be explicit because it
    changes optimizer batch composition and exact-resume provenance. Reordering
    alone does not reduce total full-history compute. Four GPUs at the same
    global batch size preserve the cycle. Measured scope and reproduction
    information are recorded in
    [evidence/training_sampling_cycle.json](evidence/training_sampling_cycle.json).

18. **True policy batches and system telemetry (20 October follow-up).** The
    teacher, compact policy and Perceiver trainer now execute multiple decisions
    in one forward/backward pass. Default global batch remains 32; microbatch 8
    means four accumulation rounds on one GPU or one round on each of four GPUs.
    The configured microbatch is capped at the per-rank update size. A smaller
    final microbatch receives its proportional weight; each decision first
    averages its valid action dimensions, preserving the original objective.

    Raw histories are packed into independent source-local blocks, with up to
    32 blocks encoded together. Geometry stays FP32 under autocast, checkpointed
    encoding remains available, and decoder/text padding receives explicit
    masks. No history truncation or point/leaf subsampling is introduced.
    The full teacher reads tensor leaf banks directly, avoiding construction of
    unused Python hierarchy parents and per-leaf CPU synchronization. Source
    clocks, completed/pending metadata and current/history separation match the
    reference archive. Cached compact reads still use the exact TREE/FLAT
    selection implementations. Canonical distance ties now use point order as
    an exact secondary key in both serial and batched visual paths, so padded
    shape changes cannot alter neighbor membership.

    The per-task sampler now shuffles without sorting length buckets. Global
    task balance and epoch candidate coverage are preserved; rotating rank
    offsets prevent a permanent task subset on each GPU. Training engine,
    sampler and rank assignment versions are recorded in checkpoint provenance.
    Old runs are intentionally not resumable through this upgrade. New batched
    checkpoints retain deterministic optimizer-boundary resume. DDP encoding
    runs inside the wrapped forward and `no_sync` covers both forward/backward.

    W&B uses `x_disable_stats=False` and hardware metadata by default, controlled
    by `tracking.system_stats`. Its background service collects telemetry on
    rank zero; no model-watch hooks or parameter/gradient histogram uploads are
    introduced. Actual offline SDK files contain GPU utilization, memory, power,
    temperature and CPU/RAM statistics. New scalar metrics expose actual
    microbatch size, accumulation rounds, history lengths and context sizes.

    Synthetic tests compare serial/batched predictions and gradients, invalid
    padding, empty banks, causal perturbations, exact leaf metadata, selected
    TREE/FLAT/Perceiver contexts, remainder weighting and two-rank CPU DDP.
    Full-shape local CUDA measurements and their limited scope are recorded in
    [evidence/batched_training.json](evidence/batched_training.json). They are
    implementation/throughput diagnostics, not evidence of learned policy
    quality, H200/B200 throughput or correction of the separately documented
    historical point-cloud coverage problem.

19. **Larger policy batch requested by the user (20 October follow-up).** Core
    policy defaults are now effective batch 64 and per-GPU microbatch 16. Four
    GPUs each process 16 decisions in one forward/backward pass per update;
    one GPU accumulates four passes of 16. The 50,000-update teacher schedule
    therefore draws 3.2 million examples rather than 1.6 million. This is an
    explicit exposure change, not an equal-exposure speed comparison.

    Learning rate, optimizer-step schedule, encoder block batch size 32 and
    system-statistics collection retain their existing settings. Compact and
    Perceiver policies inherit the core batch defaults; debug configurations
    and the router's explicit effective batch keep their own overrides.
    Existing batch-8 benchmark evidence remains labeled with its measured
    configuration. The new defaults have configuration/inheritance validation;
    no new training or Slurm job was launched for this edit.

20. **Background loading and activation memory (20 October follow-up).** At the
    user's request, policy training now loads and packs upcoming microbatches
    in persistent CPU worker processes. Core defaults are two workers per
    rank and `training.prefetch_factor: 1`, bounding outstanding work at two
    microbatches per rank. Four GPUs use eight loading workers plus four
    training processes within the current 16-CPU allocation. Workers use
    `spawn`, independent HDF5 access and one Torch thread each; the parent
    supplies its existing decision index rather than repeating startup scans.
    They prepare CPU inputs only. Trainable encoding, stochastic policy
    draws and context selection remain in the training process, as do frozen
    feature-cache reads for compact/Perceiver training.

    Core `model.checkpoint_blocks` is now false, explicitly trading additional
    activation memory for avoiding recomputation during backward. Optimizer
    checkpoint saving is unaffected. The global batch remains 64, microbatch
    remains 16, and the sampler, rank assignment, exact history coverage and
    matched TREE/FLAT supervision remain unchanged. This change does not
    implement bulk HDF5 reads, prefix-only loading or rank rebalancing.
    `training.workers: 0` retains synchronous loading with the same packing;
    debug configurations use it to avoid process overhead in tiny checks.

    Process startup affects the first batch. A bounded queue is not a claim
    of bounded bytes independent of history length, nor does it preload the
    full dataset. Use a fresh run directory for the changed core settings;
    prepared observations and verified alignment records are reused.
    The full CPU suite passed 425 tests; a subsequent five-case integration
    run added two compact/Perceiver parity cases, giving 427 distinct passing
    tests across commands. Checks cover identical zero/two-worker training
    state, stop/resume, two-rank CPU DDP, bounded work, persistent processes,
    cleanup, retry inputs and both action-alignment conventions.
    A three-update RTX 5000 Ada diagnostic used two verified real episodes,
    256 points, global batch 64/microbatch 16 and the new defaults. It
    completed with finite losses and a checkpoint; the short episodes fit
    the worker caches. Measurements and scope are in
    [evidence/prefetch_loader.json](evidence/prefetch_loader.json).
    No full-data H200/B200 throughput improvement or model-quality result
    is claimed.

21. **Larger CPU allocation for loading (20 October follow-up).** Following the
    user's request to allocate 64 CPU cores, `hpc/site_4gpu.env` now requests
    `STMEM_CPUS=64`, and core policy configurations use eight loading workers
    per rank with prefetch factor one. Four training ranks therefore have 32
    loading processes and at most 32 queued/in-flight microbatches in total.
    CPU allocation is shared by the single Slurm task's four training processes
    and their workers. Debug configurations retain zero workers.
    This increases available input preparation concurrency; storage bandwidth
    and scheduler resource availability still determine its practical benefit.
    Previous two-worker measurements remain labeled with their actual settings.
    All 28 configuration tests passed. A local planner dry-run produced one
    four-GPU job with literal `--cpus-per-task=64`, eight workers per rank,
    prefetch factor one and valid shell syntax.
    No training or Slurm submission is part of this configuration change.

22. **Standalone teacher memory profiling (20 October).** The profiler lives in
    `scripts/profile_teacher_memory.py`; normal training, model modules and
    configuration defaults are unchanged. It imports the production data index,
    packed loader, model and loss, and matches the teacher's AdamW, schedule,
    equal-example accumulation and DDP synchronization. Ten complete optimizer
    updates warm the model and allocate AdamW state before five measured updates.
    One subsequent update adds an operator trace and bounded CUDA allocation
    history. Warmup and trace measurements remain separate from the baseline.

    Temporary wrappers record encoder, adapter, decoder, backward and optimizer
    phases. CUDA events avoid synchronizing at each phase; synchronization at
    update boundaries makes timings comparable. Peak counters are harvested
    before every reset, including work outside named phases. Phase peaks include
    memory live at entry and cannot be added. PyTorch allocator counters do not
    account for external allocations such as NCCL; end-of-update free memory is
    not an exact peak headroom measurement.

    The normal sampler is the default. An explicit long-history diagnostic
    selects the latest valid decisions in the longest 10% of episodes per task,
    retaining complete causal prefixes and task balance. Length-based selection
    is diagnostic bookkeeping, never a policy feature. Neither mode consumes
    official validation/test seeds, resumes a checkpoint or saves teacher weights.
    Existing output paths are rejected; profiling has a separate W&B identity.
    Failures preserve their original exception and save available phase/memory
    diagnostics. Completed baseline measurements survive a failed detailed trace.

    `hpc/profile_memory.py` renders one allocation under
    `hpc/generated/profiles/<name>`; results go under
    `$STMEM_RUN_ROOT/profiles/<name>`. Only explicit `--submit` calls Slurm.
    Tests establish exact CPU model/optimizer parity, isolation, causal sampler
    behavior, memory accounting and failure recovery. Two-rank Gloo checks
    include spawned loader workers. A bounded real-data RTX 5000 Ada check
    validates CUDA traces and snapshots; its reduced-data/point-count scope and
    measured results are recorded in
    [evidence/teacher_memory_profiler.json](evidence/teacher_memory_profiler.json).
    Full-data H200/B200 capacity and NCCL behavior remain unmeasured locally.

23. **Explicit 100k-update teacher experiment (20 October follow-up).** At the
    user's request, `configs/teacher.yaml`
    sets 100,000 optimizer updates, global batch 128, microbatch cap 64 and
    encoder block batch size 128. Four H200 ranks receive 32 decisions each,
    so the actual microbatch is 32 with one forward/backward pass per update.
    This deliberately changes total sampled exposure to 12.8 million decisions,
    four times the previous 50,000-update/global-64 budget. The learning rate stays
    at the inherited value and decay follows the new total update count.
    Immutable validation candidates are fixed at 50,000 and 100,000 updates;
    neither is automatically selected.

    Use the existing `hpc/plan.py --plan core_seed0 --only seed0_teacher`
    workflow. Both core and central-replication manifests now select the same
    50k/100k teacher candidates, so later validation, selection and cache stages
    reference the checkpoints actually produced. The teacher override leaves
    base, compact and Perceiver defaults unchanged. The existing
    `hpc/site_4gpu.env` points to a fresh
    `runs/teacher_b128_m64_blocks128_100k` root. The existing `--output-dir`
    option selects `hpc/generated/core_seed0_validation_h200_4gpu_100k`,
    separating submission records from the earlier four-GPU plan. Resume and
    downstream stages use those same site and plan paths.

    One planner remains responsible for training submission. No new command-line
    options or submission implementation were needed. The redundant teacher
    launcher, its separate experiment YAML and dedicated tests were removed.
    Standard source configs define the run; generated files remain outputs.
    The diagram was regenerated because it displays teacher batching settings.
    The policy architecture and scientific data contracts are unchanged.

    Seventy-five relevant tests passed across configuration contracts, planner
    logging, W&B exports, infrastructure and the existing profiler's config
    preservation. Checks include both experiment manifests' candidate agreement,
    the selected teacher command and output paths, one simulated submission and
    active-job resume without duplicate submission. Shell syntax, Ruff and
    diagram freshness checks passed; the updated diagram was inspected in
    Chromium. No training or real submission ran locally; the user will submit
    on the HPC. These checks do not establish the larger batch's memory peak or
    throughput.

24. **Teacher learning-rate variant through the existing planner.** The requested
    higher-maximum comparison lives in `configs/teacher_lr001.yaml`, inheriting
    `teacher.yaml` and changing only `training.lr` from 0.0001 to 0.01. The
    schedule multiplier is unchanged: 1,000-update warmup, the same cosine decay
    over 100,000 updates and a final rate of 10% of the maximum (0.001).
    Existing teacher batching, data, model and checkpoint candidates are retained.

    `hpc/plan.py` now accepts `--teacher-config` and `--run-root`. The former
    selects the teacher YAML for training, its evaluations and cache generation;
    the latter consistently overrides generated configuration, job environment,
    stage markers and output paths. The existing `--output-dir` separates plan
    and submission records. No additional launcher or site file is introduced,
    and compact/router/Perceiver source settings are unchanged. Teacher candidate
    compatibility is checked before rendering; protocol freeze records and checks
    the selected teacher source and its inherited hashes.

    Sixty-eight configuration, planner, W&B and infrastructure tests passed,
    including variant inheritance, relative paths, output isolation, downstream
    config selection and frozen-protocol checks. A local dry-run of the actual
    variant verified four GPUs and unchanged warmup/batching/checkpoints; shell
    syntax, Ruff and the unchanged architecture diagram check passed. No training
    or real Slurm submission was performed.

25. **Compact live evaluation dashboard.** Evaluation now publishes only running
    success percentage and episode progress percentage, rather than recursively
    expanding every task, outcome, latency distribution and memory measurement
    into W&B history. The running success denominator includes every recorded
    failure, error and timeout. It is explicitly a monitoring statistic, distinct
    from the fixed-plan task-macro score in the scientific `summary.json`.
    An unrun evaluation has no success estimate. Counts, last outcome and errors
    remain in W&B summary metadata, with no per-episode metric namespace.

    Detailed aggregates are retained locally in `diagnostics.json`; per-episode
    decisions, actions, errors and measurements are unchanged. Aggregate reports
    retain the full diagnostics. Logging happens initially and after durable
    episode writes, outside measured inference. Resume progress includes all
    saved outcomes even across gaps, and video selection follows the fixed
    episode positions. Evaluation bookkeeping axes are hidden from automatic
    charts; system monitoring remains enabled. Existing run history/panels and
    running processes are not rewritten, and the source-hash resume guard is
    preserved.

    Sixty-six targeted CPU-safe tracking, evaluation protocol and infrastructure
    tests passed, including real offline W&B serialization/hidden metrics, all
    16 task names without extra chart keys, failure/timeout denominators, empty
    shards and resume across missing episodes. Ruff and diff whitespace checks
    passed. No simulator rollout, training, online W&B upload or Slurm submission
    was performed. The required diagram check reports a pre-existing mismatch:
    committed `configs/teacher.yaml` has effective batch 256, while the committed
    diagram snapshot displays 128. Only that config hash differs from the diagram
    snapshot; this logging change touches none of its fingerprinted sources.

26. **Separate evaluation groups within the existing W&B project.** New
    `job_type=evaluation` runs prefix their existing experiment/path-hash/seed
    group with `evaluation-`. Training and auxiliary-stage groups, project,
    logical run IDs, job types and tags are preserved. Historical or running
    remote runs are not edited; their existing evaluation job type can be used
    for filtering. The video cap remains two per shard, with the existing fixed
    episode selection and local storage.

    Thirty-two tracking/evaluation tests passed, including checks of group names,
    unchanged projects and stable IDs/groups across real offline W&B restart
    segments. Ruff and whitespace checks passed. No online metadata was changed
    and no Slurm job was submitted. The pre-existing diagram mismatch described
    above is unaffected by this tracking-only change.

27. **Approved balanced geometry and 32 centers per frame (21 October 2026).**
    After reviewing matched real-scene HTML previews, the user selected spatially
    balanced clustering with greater above-table point coverage. Core defaults
    now sample 2,048 visible points and reserve 75% for z>5 mm, balanced over
    10 cm XY cells after the same 5 mm voxel reduction. Remaining slots sample
    all unselected geometry; a sparse elevated set returns its unused budget.
    This uses only observed RGB-D and the calibrated table-height prior. It is
    not object segmentation; visible robot points qualify too.

    Both current and historical observations now use 32 observed-point centers:
    24 elevated plus eight global seeds, initialized by stratified FPS. Each
    occupied 10 cm XYZ cell has total weight one. Weighted Lloyd updates refine
    elevated centers, then hold them fixed while refining global centers; each
    centroid snaps to an observed cluster member. The cap is 20 iterations per
    stage. Selection is frame-local and deterministic, with no future frames,
    object identities, labels, learned features or target actions. CPU refinement
    retains the preview's FP64 internal geometry on FP32 inputs; model geometry
    and Gaussian pooling remain FP32. The original neighborhood radius, learned
    bandwidths and 128-neighbor cap are unchanged.

    A complete eight-frame block contains 256 visual and eight event leaves;
    the current context contains 32 visual plus three auxiliary tokens. Exact
    leaf coverage, separate source banks, pending-prefix construction and matched
    TREE/FLAT supervision remain unchanged. The model parameter count remains
    6,098,698; leaf count and activation cost increase. Existing effective-batch
    256/microbatch-cap 64 settings are preserved but require fresh target-device
    memory profiling. No full-history H200 capacity or throughput is claimed.

    `canonical_balanced_v2` preparation writes a separate
    `prepared_balanced_v2/` directory, with the smaller debug data under
    `prepared_balanced_v2_debug/`. It saves fixed-length original-cloud center
    indices for each required quota, padding only with -1. No larger selection
    is truncated to emulate a smaller quota. Both selector recipes, versions and
    quotas enter manifest identity; a different existing prepared format cannot
    be overwritten. Configured preparation, training and checkpoint validation
    require explicit selector settings, so old resolved YAML snapshots cannot
    silently acquire new preprocessing defaults.

    The online adapter computes the same indices once per arriving observation.
    Dataset loading and background packing transport indices and a settings
    signature; batched GPU pooling only remaps/gathers these anchors. Missing or
    incompatible packed indices fail clearly. Synthetic/scalar diagnostic frames
    can compute and cache their indices on CPU. Startup still reads only small
    supervision arrays and center layout metadata, preserving the action-only
    startup optimization. Existing verified raw-revision alignment remains valid.

    Tests cover exact reviewed-cloud/center parity, sampling invariants, prepared
    identity and old-format protection, online/offline equality, padding and
    canonical index remapping, scalar/batched gradients, prefetch/resume/DDP,
    source causality and unchanged scientific invariants. A four-record real
    HDF5 diagnostic matches online ingestion exactly and deliberately remains
    alignment-unresolved. A bounded RTX 5000 Ada BF16 forward/backward used two
    eight-frame real replay blocks at the new 2,048/32 geometry: 512 valid leaves
    and finite gradients, with CPU selection forbidden inside GPU execution.
    Small FP32 CPU/CUDA outputs and gradients agree (maximum output difference
    5.96e-8). These are implementation checks, not a trained-policy evaluation.
    The bounded real-data/device measurements and implementation hashes are in
    [balanced_geometry_integration.json](evidence/balanced_geometry_integration.json).

    Final `uv run pytest -q`: 503 passed, one skipped in 88.64 seconds. The skip
    requires the optional new-format debug prepared subset; the bounded real
    RGB-D integration above runs independently. An earlier full pass attempt
    had one intermittent PyTorch worker SIGABRT during persistent DataLoader
    teardown, after the test body. Its five-test module then passed, all eight
    fresh isolated repetitions passed, and the final full suite passed. The
    local cause is unproven; no error suppression or private queue workaround
    was added. Ruff, whitespace, batch-script syntax, the generated-config
    dry-run and the architecture snapshot/XML checks pass. All four diagram
    pages were browser-inspected; no Slurm submission was made.

    Matched previews improved nearest-center geometry and table coverage but
    showed a trade-off: one PickXtimes history block pooled 1,365/1,403 cube-point
    observations versus FPS's 1,403/1,403, both preserving all eight frames. No
    blanket object-coverage or success-rate improvement is claimed. The diagram,
    data contract and HPC preparation instructions are updated; no full-data
    preparation, long training or real Slurm submission was performed locally.

28. **Explicit four-B200 launch (22 October 2026).** The user requested four
    B200s, microbatch 64 per GPU and 128 encoder blocks per call. Added
    `b200_4gpu` to the shared planner/profiler profile table. The new tracked
    `hpc/site_b200_4gpu.env` uses partition `aiq` and typed GRES `b200`, both
    confirmed by the user's `sinfo -o '%P %G %f'` output. A teacher allocation
    requests `gpu:b200:4` on one node; one Slurm task launches one torchrun agent
    with four workers. GPU type selection remains a site setting, not inferred
    from the profile label. The existing H200 site is unchanged.

    The launch explicitly selects `configs/teacher.yaml`, which already has
    effective batch 256, microbatch 64, encoder block batch 128 and 100,000
    updates. No model, data recipe, learning rate or schedule was changed.
    A fresh B200 run root and generated-plan directory isolate checkpoints,
    tracking identity and submission state. The site retains 64 CPU cores,
    128 GB host memory, a 48-hour requested limit and online W&B. The limit's
    acceptance by `aiq` remains unverified; the supplied node listing does not
    report partition limits. The architecture diagram was reviewed and its
    snapshot check passes; displayed batching and architecture are unchanged.

    Forty-three focused planner/profiler tests passed, including typed GRES,
    one-agent/four-worker launches, fake-srun execution, configuration inheritance
    and artifact isolation. A dry-run using the actual new site with only local
    filesystem/Python paths substituted produced one teacher job with
    `--partition=aiq --gres=gpu:b200:4`, the requested batch sizes and the new
    balanced dataset. Generated batch syntax, lint and whitespace checks pass.
    No Slurm submission, GPU benchmark or training was run; B200 memory fit,
    throughput, scheduler acceptance and full-data execution remain unmeasured.

29. **Smaller B200 retry after reported OOM (22 October 2026).** The user reported
    that the 64-example / 128-encoder-block B200 job exhausted memory and asked
    to reduce it. Added `configs/teacher_b200.yaml`, extending the teacher with
    microbatch 16 and encoder block batch 32. Effective batch 256, all causal
    history, geometry, learning rate, checkpoint schedule and 100k updates remain
    unchanged. Four GPUs accumulate four passes of 16 decisions per update.
    Smaller encoder chunks reduce temporary tensors; saved activations across
    chunks still remain until backward because activation checkpointing is off.

    The B200 site now chooses a fresh `m16_blocks32` run root; documented launch
    commands select the new YAML and a fresh generated directory without resume.
    They set `PYTHONPATH` to the current checkout's `src`, avoiding the older
    evaluation worktree exported by the intervening legacy-evaluation recipe.
    The default `teacher.yaml` and its architecture diagram remain unchanged;
    the diagram source/settings review and snapshot check pass.

    Fifty-six config/planner tests passed. A relocated-site dry-run verified
    `aiq` / `gpu:b200:4`, the requested retry sizes, four accumulation passes,
    unchanged model/data configuration and generated batch syntax. No job was
    submitted or training run locally. The failure traceback was not supplied;
    CUDA versus host-memory exhaustion is unconfirmed. Fit and throughput of
    the smaller configuration still require measurement on the cluster.

30. **Further B200 reduction after a second OOM (22 October 2026).** The user
    reported another OOM at 16 examples / 32 encoder blocks. The same B200
    variant now uses microbatch 8 and encoder block batch 16, with a fresh
    `m8_blocks16` run root and generated directory. Effective batch 256 is
    retained through eight passes per rank on four GPUs. No history, geometry,
    schedule, activation-checkpointing or loader-worker setting was changed.

    A read-only accumulation audit found backward runs after each microbatch
    and loss logging detaches its value; training does not retain all eight
    microbatch graphs. Encoder chunk activations still accumulate within each
    microbatch, so the smaller microbatch is the main retained-activation
    reduction. The error log was requested to distinguish CUDA from host RAM
    exhaustion; neither the failure phase nor memory fit has been measured.

    Thirty configuration tests passed, together with a relocated-site planner
    dry-run verifying four typed B200s, eight accumulation passes, unchanged
    model/data/budget, separate output paths and generated batch syntax. The
    default-teacher architecture diagram remains unchanged and its snapshot
    check passes. No Slurm submission or training was performed locally.

31. **Traceback corrects the B200 failure diagnosis (22 October 2026).** The user
    subsequently supplied `torch.AcceleratorError: CUDA-capable device(s) is/are
    busy or unavailable`, identified as `cudaErrorDevicesUnavailable`, from
    `distributed_setup()` at `torch.cuda.set_device(local)`. This happens before
    the data loader, policy, optimizer or training batch is constructed. The
    supplied trace is not evidence that the requested microbatch exhausted
    device memory. Entries 29/30 describe changes based on the user's initial
    OOM report; earlier allocations' logs have not been compared.

    Read-only review confirms the intended single Slurm task / one torchrun
    agent / four LOCAL_RANK workers, with Slurm's CUDA visibility preserved. No
    definite launcher defect or premature repository-level CUDA context creation
    was found. NVIDIA documents unavailable devices as potentially caused by
    prohibited/exclusive compute mode or already-active device work; the exact
    site cause remains unknown. Allocation accounting, GPU visibility/mode and
    process diagnostics, and a small CUDA initialization test on the B200 node
    are required before further tuning. No speculative binding changes, driver
    changes, checkpointing changes or batch-size reversal were made. The 8/16
    variant remains available but cannot fix a device-selection failure.

    The user's subsequent four-worker standalone probe reproduces the same
    failure on `ainode01` with Torch 2.9.1+cu128, driver 580.126.20 and four
    visible B200s. All workers report `CUDA_VISIBLE_DEVICES=0,1,2,3` and device
    count four. The pre-launch `nvidia-smi` snapshot shows 0 MiB used, Default
    compute mode, disabled MIG and no running processes for all four devices.
    Rank 3 is the first reported failure at `set_device`; torchrun terminates
    ranks 0–2 before any success message, so their usability is undetermined.
    This probe imports no Chronotree modules, creates no model, and initializes
    neither W&B nor an NCCL process group. The issue reproduces independently of
    the training implementation. Fresh sequential Python processes within a
    four-B200 allocation are the next diagnostic, followed by a node comparison
    if needed. Driver/device access and fabric readiness remain hypotheses,
    not established diagnoses. No further batch or launcher changes were made.

32. **Remove saved dense geometry after a real B200 OOM (23 October 2026).**
    The user reports a four-GPU job failing after roughly 600 updates. The log
    identifies `ainode04`, a rank-zero decoder K/V allocation failure requesting
    702 MiB, 162.76 GiB actively allocated by PyTorch, and 13.32 GiB reserved but
    unused on a 178.35 GiB device. This is a genuine training OOM, distinct from
    the earlier device-initialization failure. The job followed the 16/32 retry
    instructions, but its resolved configuration and memory timeline were not
    supplied. Variable history lengths, padded decoder contexts and fragmentation
    can raise the peak; the traceback alone does not establish a growing leak.

    Auditing the trainer found backward after every microbatch, detached metric
    accumulation and bounded CPU-only prefetch. Encoder outputs from every chunk
    of one microbatch remain differentiable until that backward. Consequently,
    lowering encoder chunk size alone does not bound all retained activations.
    In particular, dense point-to-center Gaussian distances retained candidate
    tensors for the two learned bandwidth derivatives even though only the
    selected neighbors contribute. Batched pooling now performs the unchanged
    discrete ranking without autograd, gathers spatial/temporal distances, and
    differentiates their weighted distance only for the selected neighbors.
    Dense temporaries are released before edge feature processing. No points,
    centers, history frames, masks, causal boundaries, supervision, precision,
    model parameters or activation-checkpointing defaults are changed.

    The unchanged scalar encoder supplies an independent dense reference. New
    synthetic CPU checks cover content and occupancy, all output fields, learned
    bandwidth and MLP gradients, input-point/time gradients, equal-distance ties,
    invalid points, absent centers, empty blocks and framewise/joint neighborhoods.
    A saved-tensor regression fails against the previous implementation and
    passes after the fix: the small fixture's dense saved geometry falls from
    14,688 bytes to zero. The architecture diagram's neighborhood tooltip and
    source fingerprints are regenerated with the same mathematical layers,
    tensor shapes and causal boundaries.

    On the available RTX 5000 Ada, the actual-device doctor passes FP32, BF16 and
    FP16. A bounded synthetic BF16 encoder comparison uses four independent
    eight-frame blocks, 2,048 points/frame, 32 observed-point centers/frame,
    128 neighbors/center and width 256, without activation checkpointing. All
    output fields are bit-identical; maximum parameter-gradient difference is
    1.49e-8. Additional live memory at the end of forward falls from 613,761,024
    to 412,368,896 bytes; forward/backward peak above the pre-forward baseline
    falls from 677,018,624 to 487,831,040 bytes (27.9%). This is an encoder-only
    diagnostic, not a full-policy, long-history, DDP or B200 capacity claim.
    See `docs/evidence/encoder_distance_memory.json`. No data preparation,
    cluster submission or long training was performed. The existing 8/16 B200
    variant remains the conservative retry with effective batch 256; memory fit
    over all real histories still requires the user's cluster run.

    The complete CPU-safe invariant suite passes: 510 passed, 1 skipped in
    90.99 seconds; the optional real small prepared subset is absent. The diagram
    generator's snapshot and XML validation pass after regeneration, and the
    generated HTML was opened in headless Firefox and visually inspected.

33. **Selective previous-joint-command ablation (26 October 2026).**
    Following command-sensitivity and expert-prefix handoff diagnostics, the user
    requests a fresh teacher run without previous commanded joint targets.
    `model.condition_on_previous_joint_commands: false` now zeros the seven joint
    command channels before the current state MLP, every historical event MLP,
    and the compact readers' routing query. The eighth command channel (gripper),
    command availability, all measured proprioception, visual observations,
    conditioning video and source clocks remain available. This is a targeted
    input ablation, not removal of execution history or measured joint angles.
    Current, serial history, packed training, streaming evaluation, checkpoint
    inspection and cached-feature construction share the setting. Tensor shapes,
    parameter counts, leaf coverage, causal alignment and eight-dimensional
    supervision are unchanged. Raw prepared data is unchanged; no preparation
    rerun is needed. Checkpoint contract validation rejects switching the flag at
    evaluation, and frozen-cache identity includes it. Missing flags in older
    checkpoints retain the original enabled behavior.

    `configs/teacher_b200_b128_m8_blocks32_no_previous_joint_commands.yaml`
    inherits the existing low-LR recipe and changes only this flag: 100,000
    updates, peak LR 0.0001, effective batch 128, per-GPU microbatch cap 8,
    encoder block batch 32 and checkpointing off. On four GPUs this uses four
    accumulated microbatches per optimizer update. Use a new run root and omit
    `--resume` for the requested random initialization. This run tests whether
    removing command conditioning improves learned visual grounding; the
    diagnostics do not establish that this change will fix covariate shift.
    Autocast scopes, geometry, targets, action normalization and flow sampling
    have not been changed as additional experimental factors.

    The 28 new CPU synthetic diagnostics verify exact prediction invariance to
    commanded-joint perturbations across serial, batched, worker-packed, cached
    and checkpoint-reloaded inference paths; retained gripper/state sensitivity;
    unavailable commands; gradients; routing; inspector parity; and config/cache
    identity. The affected model, training, configuration, inspector and launcher
    suites pass (180 tests). A local-path planner dry-run generated one fresh four-GPU job with
    `--partition=aiq --gres=gpu:4`, 64 CPUs, 128G host RAM and 48-hour walltime;
    resolved hyperparameters and shell syntax passed. The actual-device doctor
    passed FP32, BF16 and FP16 on the workstation's RTX 5000 Ada. Architecture
    artifacts were regenerated and inspected in Chromium. These are correctness
    checks, not a real-data training or policy-quality result. No Slurm job was
    submitted. One initial existing loader test aborted a worker at teardown;
    rerunning its five-test module passed without loader changes.

34. **Matched continuations from one teacher checkpoint (26 October 2026).**
    The fresh command-ablation run is additional to the requested control and
    ablated continuations. `--fork-from` explicitly creates a new teacher run
    while restoring the parent's model, normalizer, Adam moments, scheduler,
    scaler, optimizer position and per-rank RNG. Model changes are restricted
    to `condition_on_previous_joint_commands`; data/geometry/seed, remaining
    model and training settings, effective batch, world size, sampler version
    and next sample position must match. Ordinary `--resume` retains its strict
    provenance check. A fork rejects an occupied destination, records parent
    checkpoint hash/step/W&B identity in its manifest/checkpoints, and creates a
    new W&B run. Subsequent ordinary resume preserves that lineage.

    The standalone `hpc/continue_teacher.py` prepares both branches from one
    immutable snapshot, separate configurations, output roots and Slurm scripts.
    Neither branch depends on the other. The default budget is 10,000 additional
    updates, saving immutable checkpoints at +5,000 and +10,000. The newly
    explicit `training.schedule_steps` retains the parent's cosine horizon;
    `training.steps` declares the bounded experiment endpoint. Thus a parent at
    49,978 with a 100k schedule ends both experiments at 59,978 without compressing
    LR decay into those 10k updates or restarting warmup. Finishing that declared
    experiment exits successfully; interruption before it still checkpoints and
    returns 75. This launcher does not run the core 100k teacher-selection DAG.
    Default planning snapshots/renders only; `--submit` is required for Slurm.
    Submission receipts and locked output reservations prevent duplicate fresh
    runs, and both jobs verify the pinned source hash before loading its state.

    Synthetic CPU integration checks establish exact control-fork parity with
    uninterrupted training at the same step, including parameters, Adam state,
    scheduler, RNG, sampler and losses. The fixture exercises cosine decay after
    warmup, not merely the warmup branch. The ablated fork changes learning while
    keeping normalization and LR schedule. Separate W&B identity, input mismatch
    rejection, and interrupted-fork resume are checked. The continuation and
    launcher checks pass (42 tests), including frozen snapshot reuse after a
    moving `last.pt` advances, source hashing across atomic filename replacement,
    isolated output paths, and mock-only submissions. A local-path dry-run using
    the actual 49,978-step lower-LR inspection checkpoint generated two valid
    shell scripts with a 59,978 endpoint, 100k schedule and the requested B200
    resources. Existing affected training/configuration/tracking suites pass
    (91 tests). These checks do not
    establish B200 throughput or closed-loop success. No real-data training or
    Slurm submission was performed locally.

35. **Recover the three interrupted command-conditioning experiments (27 October 2026).**
    Slurm accounting supplied by the user confirms node-down requeues for the
    matched continuations. Their restarted initial fork scripts correctly refuse
    the occupied run directories. Recovery must use each branch's own saved
    checkpoint, rather than repeat the fork from the parent. The paired launcher
    now supports `--resume` with the original run root and generated directory.
    It validates the original configuration, fork lineage, world size, sampler
    boundary and W&B identity, then writes recovery artifacts under `resume/`
    without changing the original fork plan or any checkpoint. It retains the
    declared 64,978-step endpoint for the 15k experiments and the 100k LR horizon;
    it does not allocate another 15k updates. Existing tracking files preserve
    each branch's separate W&B run.

    Both planners query the current user's full Slurm queue instead of asking
    about expired job IDs individually. Terminal jobs allow recovery; suspended,
    held, requeued and unfamiliar nonterminal states prevent duplicates. A
    failed or malformed queue query aborts submission. Paired submissions hold
    directory locks, retain receipt history and reject ambiguous earlier
    submission results. Dry-run never contacts Slurm. Recovery commands retain
    the live `last.pt` path so a subsequent Slurm requeue reloads the latest
    checkpoint. Paired recovery requires both branches to remain unfinished;
    it does not implement selective recovery of a single completed/unfinished
    pair.

    The separate from-scratch ablation uses the ordinary planner's `--resume`
    and original YAML recipe. Its current model, training, data, geometry, debug
    and seed settings match the W&B configuration recorded for run
    `e69369b3b3887b48`. Its endpoint remains 100,000. Documented shell guards
    require the checkpoint and tracking identity to exist before invoking the
    general planner, which otherwise permits starting unstarted DAG stages.
    All three use their existing run roots; no new data preparation, experiment
    configuration or optimization changes are introduced.

    CPU checks pass: 65 launcher/planner tests, including mocked Slurm states
    and synthetic checkpoint metadata, plus 72 existing fork, tracking and
    training-logging checks. The latter include interrupted-continuation resume
    correctness. Lint, diff checks and the architecture snapshot/XML check pass;
    no model or diagram changes were needed. No Slurm job was submitted locally,
    and the HPC checkpoints remain to be loaded on that system. This recovery
    does not establish the cause of, or fix, the observed GPU/runtime stalls.

36. **Fresh 32-command teacher horizon experiment (28 October 2026).**
    `configs/teacher_b200_b128_m8_blocks32_no_previous_joint_commands_h32.yaml`
    extends the existing from-scratch previous-joint-command ablation and changes
    only `model.horizon` from 16 to 32. Its parent model, training, data and
    geometry settings were checked against the locally synced 16,000-step fresh
    ablation checkpoint. Effective batch 128, microbatch 8 per GPU, encoder block
    batch 32, eight loader workers per GPU, peak LR 0.0001, 100k optimizer steps,
    and disabled block checkpointing are unchanged. Observed state and the
    preceding gripper command remain available; commanded joint targets remain
    excluded from both current and historical conditioning.

    Targets are the next 32 consecutive commands under the verified alignment,
    with the existing terminal and discontinuity masks. Execution remains four
    commands per replan at the native 20 Hz control rate: nominal prediction
    horizon 1.6 seconds and feedback interval 0.2 seconds. This changes temporal
    lookahead, not target spacing or observation cadence. Prepared balanced-v2
    point clouds and frame-local centers are reused without re-preparation.
    The learned action-position table grows from `[16,256]` to `[32,256]`, adding
    4,096 parameters (6,102,794 total). This is a fresh run with its own run root
    and tracking identity, not a strict resume of an H16 checkpoint.

    A local-path dry-run of the existing B200 site recipe renders exactly one
    teacher job: `aiq`, untyped `--gres=gpu:4`, one torchrun agent with four
    workers, 64 CPU cores, 128 GB host RAM and 48 hours. The resolved config and
    shell syntax were checked. Use the new config stem for both the explicit
    `--run-root runs/<stem>` and `--output-dir hpc/generated/<stem>` overrides;
    no site-file change is needed.

    Verification: 74 existing data-contract, batched-decoder, command-conditioning
    and configuration checks pass. A bounded synthetic CPU check with the full
    model and short, 32-point histories verifies `[2,32,8]` predictions, finite
    backward gradients including the added position rows, Euler sampling,
    post-action target alignment and terminal masking. The actual RTX 5000 Ada
    hardware doctor passes FP32, BF16 and FP16 checks. The architecture diagram
    retains its core H16 description and documents the optional H32 experiment
    separately. These checks do not measure full-history B200 memory, throughput,
    or policy quality. No real-data training or Slurm job was launched locally.

37. **Frequent, fixed-scene cross-attention telemetry (28 October 2026).**
    Teacher attention probes run every ten completed optimizer updates by
    default, independently of scalar logging and checkpoint/media intervals.
    `--attention-every` is a runtime override accepted by the trainer and
    planner; zero disables it. It is recorded as logging metadata rather than
    changing scientific configuration hashes or model state, allowing the
    existing H16 and H32 command-ablation teachers to resume their own `last.pt`
    and W&B identities.

    Rank zero observes the same fixed training examples used by the diagnostic
    point-cloud scenes, with fixed Gaussian action noise. Expert targets are
    cleared before inference; the training sampler, model modes and RNG state
    are preserved. Each probe uses FP32 observation encoders and the configured
    autocast precision for context/action decoding. Cross-attention is measured
    on the final Euler evaluation (`u=7/8` with eight steps), across every decoder
    layer, head and predicted-action query. Other ranks wait before beginning
    the next optimizer update. Geometry inputs can be retained, but learned
    visual features are recomputed from the current weights.

    The six disjoint groups are current visual, current state, goal, clock,
    historical visual and historical robot-event tokens. Their masses sum to
    one. Current/history unions exclude goal and clock. Conditional group
    entropy is computed per head/query, normalized by the log of the group's
    valid-token count, then averaged. Singleton entropy is zero; empty-group
    entropy and relative mass are undefined and omitted. The uniform-token
    baseline and measured-to-uniform ratio distinguish actual concentration
    from the much larger number of historical tokens. Attention statistics
    remain descriptive and do not replace action-sensitivity tests.

    Detached hooks reuse the actual decoder Q/K projections and reduce score
    statistics in bounded key chunks. The SDPA output, trainable parameter set,
    target construction and causal boundaries are unchanged. W&B exposes a
    compact set of attention curves; additional scalar details remain available
    without creating a separate panel for every head/layer. Probe runtime is
    recorded rather than assuming the extra work is free. Full-history B200
    overhead must be measured on the resumed jobs.

    Verification: 195 targeted checks pass, including tracking, logging,
    bit-identical training/resume state with changed diagnostic cadence, scene
    probes, attention statistics, planner controls, routers, teacher forks and
    batched/DDP gradients. An eleven-update synthetic CPU run logs attention
    exactly at update ten independently of scalar logging. Two-rank CPU runs
    with probes disabled versus every update retain bit-identical model, Adam,
    scheduler, scaler, sampler, per-rank RNG and provenance state. Additional
    probe checks cover target isolation, fixed input reuse, learned-feature
    recomputation, model/gradient/RNG preservation and cleanup after failures.
    The actual-device doctor passes FP32, BF16 and FP16. The two H16/H32
    local-path resume dry-runs each render
    one four-GPU `aiq` job with the existing checkpoint and tracking identity,
    unchanged scientific config, 64 CPUs, 128G host RAM and 48 hours; no Slurm
    submission was performed. Actual-checkpoint inference on the RTX 5000 Ada
    used two released VideoUnmask training scenes at decision 32, each with
    3,269 context tokens. The first probe took 1.329 seconds; two warm probes
    averaged 0.806 seconds, compared with 0.768 seconds for the same inference
    without attention instrumentation. At ten-update spacing the measured warm
    total probe cost amortizes to about 0.081 seconds per optimizer update on
    this device and these scenes. The check performed no training updates and
    used offline W&B. These numbers do not establish B200 overhead or behavior
    on the full task set. Detailed local evidence is retained under
    `runs/inspection/attention_logging_20261028/`.

38. **Frozen CLIP descriptors and matched measured-state ablation (28 October 2026).**
    Implement `teacher_fv_prop.yaml` and its inherited `teacher_fv_no_prop.yaml`
    as fresh H32/K4, native-20-Hz teachers: effective batch 128, microbatch eight,
    encoder block batch 32, peak LR 0.0001 and 100k updates. Comparison snapshots
    are 25k, 50k and 100k. Shared trainable modules receive identical initial
    weights and both arms use the same deterministic sample order. Both disable
    all previous commanded joint targets, gripper commands and availability.
    FV-NoProp additionally removes current measured-state and historical event
    tokens, including measured-end-effector anchors. Removed state slots do not
    buy extra visual observations. The optional current-only proprioception
    mode is implemented but is not another required run. Metadata ablation
    remains a separate follow-up.

    The frozen backbone is the official pretrained OpenAI CLIP RN50 through
    `layer1`, not global attention pooling: native RGB256 produces 256-channel
    64×64 maps. Camera/pixel provenance follows existing XYZRGB selection
    indices exactly. Bilinear lookup uses feature origin one pixel, stride four,
    border padding and `align_corners=False`. Raw sampled FP16 descriptors are
    cached before trainable LayerNorm and 256→128 projection. Point geometry,
    balanced-v2 sampling, frame-local centers and causal boundaries remain
    unchanged. The backbone is separately frozen in eval mode, excluded from
    the optimizer, and its online cost is included in observation preprocessing.

    Feature sidecars are versioned separately from prepared geometry and include
    source/geometry identity, CLIP checksum, preprocessing, coordinate mapping
    and strict FP32 backend settings. An implementation check exposed that
    ambient TF32 settings changed descriptors; the final extractor now scopes
    cuDNN enabled/deterministic, benchmarking and TF32 disabled, and highest
    float32 matmul precision, restoring caller settings. Caches produced under
    the earlier contract are rejected. Production offline/online descriptors
    match exactly under the final contract, including outer BF16 autocast and
    high matmul precision. Complete caches are immutable, partial caches resume
    committed rows, and diagnostic partial-frame caches cannot train a policy.
    Picklable row references prevent multi-gigabyte descriptor histories from
    accumulating in worker queues; bounded local block batches materialize them.

    Evaluation-only instrumentation reports contact grasp, new grasp from reset,
    lift, target-position error and commanded-versus-observed TCP error without
    changing official success or allowed inputs. PickXtimes tracks its target
    cube; VideoUnmask tracks the first required container (`bin_0`). Terminal
    wrapper extra-step states are excluded from active diagnostic aggregates.
    Unsupported tasks and diagnostic failures are explicit. Details remain in
    episode JSON and `targeting.json`, preserving the two-chart W&B dashboard.

    Verification: the full CPU suite passes 724 tests with one skipped legacy
    real-data-path check; the actual released two-episode subset was checked
    explicitly at its inspection path. The final strict-FP32 sidecar contains
    464 frames and 491,310,800 bytes; local extraction measured about 17.4
    frames/s. Both arms completed a real one-update forward/backward check and
    production short rollouts on PickXtimes and VideoUnmask validation scene 0.
    All four rollouts generated finite H32 chunks, issued K4 replans, wrote
    videos and targeting reports, and reached their deliberately short limits
    without feature/policy/simulator errors. These are execution checks, not
    evidence of better targeting. The actual-device doctor and architecture
    snapshot/XML checks pass; generated teacher jobs have separate run roots
    and request four untyped GPUs on `aiq`, 64 CPUs, 128 GB RAM and 48 hours.
    No Slurm job or full cache generation was launched. The
    [experiment guide](frozen_vision_experiment.md) provides explicit preparation,
    capacity profiling, teacher-only submission and matched evaluation commands.
    Full-history B200 memory/throughput and trained behavior remain unmeasured.

39. **Recover frozen-feature pixels from immutable canonical points (28 October 2026).**
    HPC feature preparation failed at the first BinFill frame after passing the
    raw-file checksum. The old implementation repeated geometry selection and
    required bitwise equality with stored FP32 XYZRGB. A local real-data audit
    reproduced that failure by changing CPU MKL dispatch: 1,401 of 2,048 rows
    differed by at most 5.96e-8 metres on the first VideoUnmask frame. On later
    frames, small arithmetic differences also changed voxel representatives and
    selected rows. The HPC log does not identify its original CPU arithmetic;
    the local audit establishes a real portability bug, not a measured hardware
    diagnosis for that particular node. Replacing equality with a loose
    whole-cloud tolerance would not resolve changed selection safely.

    Offline descriptor preparation now reads canonical XYZRGB and validity
    directly, without rerunning sampling. FP64 inverse projection proposes a
    source camera's integer pixel; exact RGB and actual recorded-depth
    backprojection must match within 1e-6 metres per XYZ coordinate. A unique
    correspondence is required. Only bitwise-identical camera candidates with
    positive voxel deduplication may use the original stable front-camera tie;
    other ambiguity or absent correspondence fails. The bound validates the
    pixel, never permits replacing a point. Geometry, centers, ordering, masks,
    alignment and online point sampling are unchanged. Descriptor identity is
    unchanged because the source-pixel/CLIP recipe is unchanged; compatible
    existing partial caches resume and complete caches remain immutable.

    `prepare_features --check-geometry --max-frames N` checks at most N frames
    per task on CPU without CLIP weights, output writes or full-file hashing.
    This is a bounded correspondence diagnostic, not a completed-cache or raw
    integrity certificate. Production preparation still checks the full raw
    SHA256 and validates correspondence for every newly written frame.

    Verification: native and MKL-compatible CPU paths recovered exactly the
    existing camera/pixel indices for all 464 local released VideoUnmask frames,
    with no changes to canonical points or validity. A separate two-frame GPU
    extraction under MKL-compatible arithmetic produced bit-identical FP16
    descriptors and provenance versus the earlier cache, with an unchanged
    prepared-file SHA256. Synthetic regressions cover small rounding, changed
    row ordering, wrong RGB/depth/geometry, ambiguity, padding, interrupted
    writer resume and the bounded read-only CLI. The full CPU suite passes
    741 tests with one skipped legacy-path real-data check; the actual subset
    was checked explicitly at its inspection path. The actual-device doctor
    passes FP32/BF16/FP16, Ruff and the architecture snapshot/XML checks pass.
    Evidence is retained under the ignored directory
    `runs/inspection/fv_geometry_backend_audit/`. The full 16-task HPC cache
    remains unrun locally; no Slurm jobs were submitted.

40. **Optional matched 10 Hz observation/action cadence (29 October 2026).**
    Add fresh `teacher_fv_prop_10hz.yaml` and `teacher_fv_no_prop_10hz.yaml`
    variants. Keep eight retained frames per local block and 32 visual centers
    per retained frame; do not truncate history to eight blocks. The simulator
    remains at native 20 Hz, while `data.observation_stride=2` retains source-local
    indices 0,2,4,... independently in conditioning and execution. Original
    source indices/timestamps are not renumbered. The retained eight-frame block
    covers twice the nominal time of the full-rate block; temporal-kernel units
    remain native recorded-frame units. Current-only input remains distinct from
    strictly preceding retained history.

    `model.action_stride=2`, H16 and execute=2 predict the first aligned expert
    command of each two-native-step interval (post-action targets i+1,i+3,...).
    Every command of the interval must exist; joint validity gaps invalidate the
    remaining chunk, including gaps at unselected intervening commands. Gripper
    validity covers the whole corresponding hold interval. Rollout holds each
    target for two native steps, inspects termination on each step, and replans
    after four native steps. Skipped observation frames bypass cloud/CLIP/center
    processing while retaining native clocks and full-rate video/command records.
    Intentional skips are distinguished from missing simulator observations.

    Reuse prepared geometry and CLIP sidecars. The current episode reader still
    reads native geometry rows; sampling reduces encoded history and descriptor
    materialization, not all geometry I/O. Native-action normalization is retained
    for a matched scale. Data identity and checkpoint validation record both
    strides, preventing silent changes when resuming/evaluating. Frozen encoder
    caches count retained-prefix frames rather than native decision indices;
    TREE/FLAT retain identical leaf coverage. Config validation requires training
    decision and rollout replanning boundaries to fall on retained observations.
    Existing configurations default to stride one and remain unchanged.

    Verification: 775 CPU tests pass, with one legacy-path real-data check skipped.
    Tests cover alignment, intervening invalid commands, causal subsampling,
    native clocks, frozen-cache/offline/streaming parity, held targets, immediate
    termination and actual skipped feature work. Both full-size model variants
    completed one real-data GPU update with microbatch/effective batch one on the
    local RTX 5000 Ada; this does not establish four-B200 capacity/throughput.
    The one-update FV-NoProp checkpoint completed a deliberately short official
    validation rollout with H16, 10 Hz sampling, 33 retained conditioning frames,
    three replans and nine native commands; it reached the short timeout without
    policy/infrastructure errors. This is execution evidence, not task learning.

    On fixed released VideoUnmask training episodes 0 and 1, native-rate expert
    replay succeeded at 161 and 152 issued commands. The held 10 Hz replay
    grasped the target in both but exhausted its available full hold intervals
    at 160 and 152 commands before success. A separate bounded settling check
    held the final target for up to one extra second; success occurred after
    two and one extra native steps respectively. This establishes small timing
    changes on those two scenes, not general preservation of demonstrations.
    Evidence is under `runs/inspection/temporal_10hz_20261029/`. The actual-device
    doctor, Ruff, generated architecture snapshot/XML and visual layout checks
    pass. A planner dry-run requests four untyped GPUs in `aiq`, 64 CPUs, 128G
    host RAM and 48 hours, with a separate run root. No Slurm jobs were submitted.

41. **Frozen-feature training throughput investigation (29 October 2026).**
    W&B run `9cb42f0d49592774` (job 63462, four B200s on ainode05,
    FV-NoProp at 10 Hz) reported 70--230 seconds per update over its first
    twelve updates. The older XYZRGB H32 run `5caa7c32fc1dff11` on ainode01
    had a median 3.63 seconds over 300 sampled updates. These are observations
    of different runs/nodes, not a controlled hardware comparison. In the first
    telemetry snapshot, 71--90% of sampled GPU utilization values were zero
    for the new run, versus median 95--96% utilization in the older run.

    The descriptor path exposes a concrete accounting and scheduling problem:
    loader workers return `FeatureRow` references, and `encode_history_bank`
    materializes their payloads synchronously inside forward. Thus the measured
    approximately 0.026-second loader wait excludes descriptor reads/copies and
    host-to-device transfers. Each retained frame adds 1 MiB of FP16 descriptors
    (2048 points x 256 dimensions), versus 48 KiB of FP32 XYZRGB. Step 9's
    rank-zero history implies 4.41 GiB of logical descriptor reads per rank per
    update, or about 17.65 GiB across four ranks if histories are comparable.
    These are logical payload estimates, not measured filesystem traffic.

    Bounded local diagnostics on RTX 5000 Ada isolate the overhead. For 32
    repeated real-data blocks with inputs already on GPU, encoder forward plus
    backward took 146 ms for XYZRGB and 171 ms with frozen features. For the
    full model with eight copies of a fixed real VideoUnmask training decision
    (95 retained history frames), CPU-resident descriptors and ordinary CPU
    copies/device transfers, forward plus backward took 0.484 versus 0.829
    seconds. These checks exclude distributed synchronization, optimizer work,
    varying histories and cold storage; they do not predict B200 throughput.
    A separate CPU reader check copied 256 MiB in about 0.100 seconds from the
    warm local filesystem cache, with zero major faults. The actual-device
    doctor passed. Scripts and detailed results are retained under ignored
    `runs/inspection/fv_performance_20261029/`; W&B snapshots are under ignored
    `runs/inspection/fv_speed_20261029/`.

    The earlier B200 FV long-history profile `7460b744fd5dc6e0` recorded warmup
    updates of 383, 95, 18.6, 17.7 and 18.0 seconds, then one measured update
    of 18.23 seconds. This supports cache sensitivity, but is not a streaming
    full-dataset throughput guarantee. Attention diagnostics cost 4.45 seconds
    at update 10 of the new run and occur outside `train/step_seconds`, as do
    checkpoint and scene logging. They do not explain the per-update slowdown.

    Prioritize bounded descriptor prefetch, reusable pinned buffers, overlapped
    device transfer, and separate per-rank descriptor-read/transfer/compute
    timing. Stage immutable sidecars on node-local storage if actual capacity
    and access permit; `STMEM_SCRATCH_ROOT` alone does not implement staging.
    More geometry-loader workers or a larger microbatch do not remove the
    foreground descriptor path or its bytes per effective batch. The exact HPC
    storage/communication breakdown remains unmeasured, and no speedup is
    promised. This investigation changes no model, sampler, training settings,
    checkpoint or dataset; it submits no jobs.

42. **Bounded frozen-descriptor I/O pipeline (29 October 2026).**
    Frozen-vision packed history now loads actual raw descriptors on a rank-local
    producer thread, overlapping upcoming encoder chunks with computation.
    `STMEM_FEATURE_PREFETCH_CHUNKS` defaults to two; zero selects synchronous
    loading for comparison. CUDA uses reusable pinned CPU slots and a separate
    copy stream. A slot waits for its previous transfer before reuse; each GPU
    result has independent storage and a consumer stream dependency, so autograd
    and activation recomputation never see overwritten descriptors. Read-only
    file mappings are reused across chunks within a bank. CPU consumers keep
    owned outputs and never initialize CUDA. Errors propagate to the consumer,
    and context exit joins the producer. A blocked filesystem read still has
    to return before that thread can finish.

    This preserves point order, descriptors, padding, sampling, full causal
    history, targets, trainable projection and model shapes. The bounded queue
    is separate from the geometry DataLoader queue; it does not preload entire
    episode descriptor tensors. At 32 eight-frame blocks, 2048 points and
    depth two, pinned buffers use at most 512 MiB per rank. GPU descriptors
    already consumed by the encoder may remain live until backward, as before.
    Runtime settings are recorded in the manifest and W&B summary but excluded
    from scientific checkpoint compatibility. Training logs read walltime,
    exposed host queue wait, CUDA transfer-event time, logical descriptor bytes,
    padded transfer bytes and chunks; max-rank times expose slower readers.
    These overlapping phases must not be added into an update duration. Timing
    events are collected only when explicitly enabled by a measurement interval.

    Optional `stmem.data.stage_features` stages finalized task sidecars once
    before torchrun, under an explicit existing `STMEM_SCRATCH_ROOT`. It checks
    identities and capacity, locks concurrent copies, verifies SHA256 readback,
    publishes atomically and recovers a completed copy whose record publication
    was interrupted. Unchanged verified copies are reused via stat fingerprints,
    without full rehashing on every launch/rank. `STMEM_FEATURE_CACHE_ROOT`
    redirects readers without altering scientific configuration or data identity.
    No other data are evicted. The user has not identified local scratch and
    requested that staging remain disabled; both site defaults remain empty.

    A CPU end-to-end stop/resume diagnostic changed prefetch from zero to two
    and relocated sidecars, preserving model, optimizer, scheduler, sampler,
    RNG and provenance exactly. Focused CUDA tests preserve packed predictions
    and parameter gradients exactly, including activation checkpointing and a
    nondefault consumer stream. They also check pinned-slot reuse with retained
    GPU inputs, padding, ordered reads, bounded lookahead and failure cleanup.
    Staging tests cover concurrent copies, insufficient capacity, altered
    identities, interrupted publication and exact reader/data identity parity.

    A bounded production-shape BF16 diagnostic on RTX 5000 Ada used eight copies
    of one real VideoUnmask decision with 95 retained history frames, actual
    FeatureRow reads, 32-block encoder chunks and warm local files. Median
    forward-plus-backward time was 0.985 and 0.988 seconds in two synchronous
    baseline repetitions, versus 0.608 seconds with prefetch depth two. Peak
    CUDA allocation stayed near 14.25 GB in all three runs. Predictions and loss
    were bitwise identical. Relative gradient L2 difference was 0.000773 with
    prefetch, compared with 0.000823 between synchronous repetitions (maximum
    absolute difference 0.0009765625 in both), consistent with existing BF16
    backward nondeterminism. This excludes optimizer work, distributed
    synchronization, varying histories and cold/shared storage, and is not an
    HPC throughput guarantee. Evidence is under ignored
    `runs/inspection/feature_io_20261029/`. No Slurm jobs or full-data copies
    were performed; no dataset preparation or new training run is required.

    Final CPU-safe suite: 806 passed and four skipped (three CUDA-only tests
    were separately exercised on the actual GPU; the optional real-subset
    test lacked its expected fixture location). The actual-device doctor,
    focused CUDA tests, Ruff, architecture snapshot/XML check and browser
    layout inspection pass. An earlier suite attempt observed one DataLoader
    worker abort during shutdown; the loader/resume subset (11 tests) and the
    subsequent complete suite passed without changing loader shutdown code.

43. **Fresh current-visual-and-goal policy (29 October 2026).**
    The requested visual-grounding experiment uses `model.history_mode: none`,
    while existing configurations default to `full`. It is separately trained
    from scratch, not the compact policy's history-dropout `CURRENT` readout.
    The current visual encoder and conditional flow decoder remain the same;
    the context is at most 32 observed current visual tokens plus one task-goal
    token. Historical event, numerical state and source-clock modules are not
    instantiated. No preceding command field, including gripper/availability,
    is consumed. Current visual metadata retains observed spatial geometry and
    constant type/resolution fields, but all four absolute/relative time fields
    are zeroed. The inactive temporal Gaussian bandwidth is frozen because the
    current encoder processes a single frame. The policy has 5,887,881 active
    trainable parameters plus that one inactive scalar; the 244,576-parameter
    external CLIP image encoder remains frozen and outside the optimizer.

    The selective training reader loads current-frame geometry/features and
    aligned action targets without materializing point-cloud histories. Online
    deployment retains the latest current frame and skips encoding the supplied
    initial conditioning video. It therefore does not compute a full history
    merely to discard its output. Target construction retains the verified
    revision-level alignment, held-action interval masking and terminal masks.
    Existing full-rate `prepared_balanced_v2` geometry and CLIP sidecars are
    reused without another preparation pass.

    The isolated `teacher_current_only_fv_no_prop_10hz.yaml` recipe retains the
    latest frozen-vision no-proprioception experiment's H16/10 Hz targets,
    two-target execution/replanning, 1e-4 peak learning rate and 100k updates.
    It requests two H200s, effective batch 128 and microbatch 64 per rank.
    `site_h200_2gpu.env` selects `gpuq` with untyped `--gres=gpu:2`, 32 CPU cores,
    128 GB host RAM and 48 hours. This resource request is not a measured H200
    memory or throughput result. The planner allows the standalone teacher and
    its checkpoint-selection evaluation while preventing this diagnostic from
    entering the main compact TREE/FLAT training pipeline.

    Discarding supplied conditioning and past events is an intentional
    user-requested deviation from the benchmark's full-information contract.
    Some tasks are not solvable from current observation and text alone. The
    diagnostic therefore emphasizes first approach/grasp and cube-position
    sensitivity, with full task success reported separately. It neither weakens
    exact memory coverage nor changes matched TREE/FLAT supervision in the main
    method. Failure would not prove that this architecture cannot learn visual
    grounding; optimization, supervision and visibility still matter.

    The architecture generator adds a separate sixth page, leaving the core
    full-history pages and parameter counts intact. All three artifacts are
    regenerated from code/configuration, and the new experiment workflow is in
    `docs/current_only_experiment.md`. No HPC job is submitted by implementation
    or diagram generation, and no learned result is claimed.

    The actual HTML rendered all six pages in Chromium with no overflowing
    text bounds; the new page and navigation were visually inspected. The
    generated snapshot/XML check, Ruff and whitespace checks passed. Layout
    evidence is retained under `runs/architecture_diagram/current_only/`.

    Bounded hardware verification on the available NVIDIA RTX 5000 Ada (32 GB):
    `uv run python -m stmem.doctor` passed FP32/BF16/FP16 attention/matmul backward
    checks. Two real-data VideoUnmask training updates used microbatch 64, two
    loader workers and BF16, with 1,494,844,928 bytes (1.39 GiB) peak allocated
    GPU memory. Every sample had zero history frames/leaves/context tokens.
    The two fixed probes each had 33 context tokens, zero history/clock attention
    mass, and produced point-cloud diagnostics. The local update batch was 64
    on one GPU; the separate two-process CPU/Gloo test exercised global batch
    128 with 64 samples per rank. Distributed gradients matched the reference,
    including visual parameters unused by the final accumulated microbatch.
    Stop/resume matched uninterrupted model, optimizer, scheduler, scaler, RNG
    and sampler state bit-for-bit.

    A real VideoUnmask validation reset/rollout with this two-update diagnostic
    checkpoint executed five native commands and reached its deliberately short
    step limit with no errors (requested limit 4; wrapper-reported effective
    limit 6); conditioning features and all history tokens
    were omitted. This is an interface/rendering check, not a task-success
    result. Logs and local configurations are retained under
    `runs/inspection/current_only_20261029/`. The two-H200 planner dry-run and
    generated shell syntax passed, with `--gres=gpu:2` and one two-worker
    torchrun agent. H200 training/throughput remains unmeasured.

    Final CPU-safe regression run: `CUDA_VISIBLE_DEVICES='' uv run pytest -q`
    passed 849 tests, with three CUDA-only tests and one optional small-data
    fixture skipped. The real-data GPU training and simulator checks above ran
    separately. Ruff and `generate_teacher_diagram.py --check` also passed.

44. **Open-ended teacher continuation at the original LR floor (30 October 2026).**
    The user requested that H32 run `5caa7c32fc1dff11` continue beyond its
    original 100k endpoint. Its existing cosine scheduler already clamps at
    10% of peak LR; no scheduler change is needed. The explicit runtime flag
    `--train-until-stopped` removes only the teacher's optimizer-step stopping
    boundary. A resume before 100k follows the remaining original decay, then
    holds LR at 1e-5. Adam state, warmup position, scheduler state, RNG, sample
    order and strict scientific provenance remain unchanged. The original
    configuration is frozen from the run's saved JSON into YAML rather than
    re-inheriting new defaults or editing `training.steps`/`training.lr`.

    Continuation metadata records its original activation step, original step
    budget, schedule horizon and final LR. Every subsequent resume requires
    the same explicit flag, even before 100k, preventing accidental restoration
    of the finite endpoint. W&B retains the existing run identity and logs
    the absence of a stopping target separately from the original schedule.
    Planned immutable checkpoints are preserved, including 100k; periodic
    `last.pt` and previous-copy saves continue afterward. A checkpointed stop
    exactly at or beyond the original endpoint returns 75, leaves the stage
    incomplete and removes any stale teacher completion marker.

    The loader accepts `steps=None` with an actual unbounded iterator, retaining
    its bounded prefetch queue and optimizer-boundary sampling. New open-ended
    worker tests exposed a Torch IPC shutdown abort when pending tensor
    transfers remained active. Open-ended cleanup now stops sampler refill and
    drains at most one bounded prefetch queue with a five-second total drain
    deadline before the existing worker shutdown. Finite-loader cleanup is
    unchanged, and genuine worker errors still propagate.

    The planner permits this mode only for explicit teacher-only resume jobs
    with an existing checkpoint. The flag is part of stage identity so an old
    completed stage can be reopened; active-allocation checks and submission
    receipts are retained. No dependent experiment DAG is implicitly started.
    Slurm allocations remain bounded by the site walltime (48 hours here),
    with the existing checkpoint-stop signal; no automatic resubmission occurs.
    Repeating the same resume command continues the same run for another
    allocation. Extending exposure is an intentional user-requested change to
    this diagnostic experiment, not a modification of the matched TREE/FLAT
    supervision or causal data contract.

    Validation: 17 continuation tests, ten loader tests, 69 planner/infrastructure
    tests and 70 existing training/attention/fork/prefetch regressions pass.
    The synthetic CPU checks include two-rank CLI training, exact LR values
    before/at/after the schedule endpoint, immutable checkpoint preservation,
    W&B identity with a mocked SDK, and bit-identical interrupted continuation
    for model, optimizer, scheduler, scaler, RNG and sampler state. A read-only
    audit of the synced real H32 checkpoint at step 39,000 verified the saved
    scheduler/LR and unchanged model/training hashes through a four-B200
    dry-run; generated shell syntax passed. Evidence is under
    `runs/inspection/constant_lr_tail_20261030/`. The actual RTX 5000 Ada device
    doctor passed FP32/BF16/FP16 checks. Ruff, whitespace and diagram snapshot
    checks pass; all diagram outputs were regenerated, with only source hashes
    changing. No real-data training or Slurm job was launched for this feature.

45. **Repeatable checkpoint inspections (31 October 2026).** The user requested
    the usual local checks on three newly transferred teachers and a reusable
    launcher. `scripts/inspect_checkpoints.py` now runs tracked offline,
    grounding and expert-prefix diagnostic modules from an immutable rsync
    bundle, with explicit local assets in `configs/inspection.yaml`. No module
    imports ignored historical Python helpers. Existing diagnostic data remains
    ignored and is referenced through local links; no data regeneration or full
    download is performed.

    The prior scenes, prefixes, action/observation cadence and paired-noise
    protocol are retained. Real cube relocation is rerendered through both
    cameras. Point-cloud viewers distinguish predicted FK paths from executed
    commands, and native-time metrics compare 10/20 Hz policies fairly.
    Reports separate task success, partial grasp/lift, expert action fit and
    counterfactual response; bounded caps are not benchmark failure rates.
    The 60k frozen model lifts the cube in the validation probe but still fails
    the separate PickXtimes training scene from reset. Detailed measurements
    and caveats are in `docs/checkpoint_inspection_20261031.md`.

    SHA256/CRC and checkpoint-state audits precede inference. Asset and policy
    source identities are rechecked after stages. Resume reuses matching
    results while independently validating arrays, commands and media. Runtime
    identities and stage-code hashes prevent accidental mixing after upgrades.
    Output locks and signal-driven process-group cleanup prevent overlapping
    launchers. The current suite completed 45 policy handoffs plus two expert
    controls, 3,250 offline predictions, reset point clouds and fresh rollouts.
    Fifty-five focused CPU tests, Ruff and diagram consistency checks pass.
    No production model/optimizer implementation, training run, Slurm job or
    test-seed tuning was changed or launched.

46. **Explicit validation execution-length override (31 October 2026).** The
    user requested HPC evaluation with eight executed actions per chunk. Added
    `stmem.evaluate --execute-actions N`, counting predicted targets, retaining
    the checkpoint action stride and horizon. The existing `execute` contract
    remains strict everywhere else; evaluation authorizes just this single
    field and validates all other learned inputs/geometry/cadence unchanged.
    The flag is validation-only and cannot bypass the frozen test protocol.

    Eight targets mean eight native commands for the 20 Hz teachers and sixteen
    native commands for the 10 Hz frozen-feature teacher. No interpolation,
    observation resampling or checkpoint rewriting is introduced. Original and
    effective execution settings are recorded in evaluation manifests, W&B and
    episode records; different execution lengths cannot share an output's
    resumed results. Generated action chunk lengths stay16/32 as trained.

    The supplied HPC commands reuse the already evaluated immutable Oct31
    snapshots and fixed validation scenes, with new output directories and ten
    videos per job. They request one untyped GPU on gpuq per model. Eighty-five
    targeted CPU tests pass, including real executor stride/termination checks
    and tiny-checkpoint loading/hash/metadata/resume checks. Read-only preflight
    passes on all three real checkpoint/config pairs; doctor passes FP32/BF16/
    FP16 on the actual RTX5000 Ada. Shell syntax and Ruff pass. Diagram notes
    and all three artifacts were updated, checked and visually inspected. No
    evaluation was submitted to Slurm or run on test seeds for this change.

47. **Parallel validation in one allocation (31 October 2026).** The user
    requested faster repeated evaluation and at least four episodes per task.
    `hpc/evaluate.py` snapshots a checkpoint and renders one allocation with
    four untyped GPUs on gpuq, 64 CPUs, 16 independent simulator processes and
    four official validation episodes per task. Thirty-two workers are an
    explicit option. The existing single-worker path remains available.

    Workers receive disjoint CPU affinities before importing native libraries,
    bounded thread counts and one allocated GPU UUID. Policy inference and
    SAPIEN rendering are checked against the same physical PCI identity. The
    pinned official builder is retained, with a private factory namespace
    supplying its rendering device. CPU physics, reset seeds, observation and
    action cadence, causal history and policy architecture are unchanged.
    Processes own separate simulators, policies and streaming state; this does
    not introduce batched decoder inference across episodes.

    One parent W&B run reports success and progress. Its fixed planned
    denominator includes missing work and infrastructure failures. Immutable
    manifests, per-episode identity and completion markers prevent mixed
    checkpoints or protocols, duplicates, and successful partial aggregates.
    Ten videos are assigned globally across tasks, independently of worker
    count, and linked from the parent output. Signals and worker crashes clean
    up process groups; explicit resume retains completed episodes and their
    original seeds. The launcher defaults to dry-run, preserves its copied
    weights if live `last.pt` advances, and rejects duplicate active jobs.

    Validation: 93 focused CPU tests pass, including aggregation, lifecycle,
    signal races, device identities, CLI/sharding, immutable input snapshots,
    shell rendering and execution-length regressions. Real-checkpoint dry-runs
    for 16/32 workers request `gpu:4`, 64 CPUs, 64 episodes and ten videos;
    generated shell syntax passes. The actual RTX5000 Ada doctor passes
    FP32/BF16/FP16. Two real renderer processes also pass concurrent reset and
    stepping checks. A complete supervisor smoke with the frozen 60k policy
    compares one and two workers on the same two PickXtimes validation scenes:
    all 25 native command vectors per scene are bit-identical, physical device
    placement is verified, and each run saves one video with zero infrastructure
    errors. The 24-step cap makes this a bounded integration diagnostic, not a
    benchmark success estimate. Evidence is under
    `runs/inspection/parallel_evaluation_smoke_20261031/`.

    Architecture artifacts were regenerated and all six HTML pages reviewed.
    Four-H200 throughput, peak memory and 16-versus-32-worker contention remain
    unmeasured locally; no speedup factor is claimed. No Slurm allocation,
    training or test-seed tuning was launched.

48. **Persisted hierarchy and family-specific compact reads (3 November 2026).**
    The user authorized removing repeated hierarchy construction after the
    prefetched compact run remained input-bound. Recent production measurements
    showed mean step time 14.08s and maximum-rank input wait 14.02s over 40 updates;
    a nearby 40-update window had zero block-cache hits in 56,833 requests. These
    are observations of the previous implementation, not speed predictions.

    A separately fingerprinted parent sidecar reuses the immutable encoded
    leaves through HDF5 virtual mappings. It stores deterministic FP32 parents,
    topology and causal decision roots once; completed subtrees are shared,
    while pending-block encodings remain separate causal variants. Leaf payloads
    are not duplicated. The sidecar is location-bound and the original encoded
    shards must remain present. Independent hashes, atomic task publication and
    episode commits protect construction/reuse. No raw preprocessing or neural
    encoding is repeated.

    Compact workers sample the unchanged family, budget and RNG sequence first.
    TREE/UNIFORM traverse indexed topology and gather selected payloads. FLAT
    scans the same causal leaves and constructs exact selection-dependent
    residuals without building trees. CURRENT skips historical payload reads.
    Metadata ages remain read-time values; no learned inputs, causal boundaries,
    leaf coverage, teacher weights or TREE/FLAT supervision change. Worker read,
    selection and residual-effort timers are reported separately from exposed
    cross-rank input wait. Background effort times are not additive step times.

    The compact launcher now defaults to two untyped GPUs on gpuq, 64 CPU cores,
    16 workers per GPU, one prefetched microbatch per worker, effective batch 128
    and microbatch 32. This CPU scaling is an authorized resource experiment,
    not a measured HPC speedup. Old named plans remain immutable; fresh indexed
    runs use a distinct output by default. Hierarchy preprocessing is task
    parallel and CPU-only, reserving one untyped GPU per task because the user's
    cluster does not offer a usable CPU-only allocation. No Slurm jobs were
    submitted by the assistant.

    Validation: 146 focused CPU tests passed, including exact selected-context
    parity, causal prefixes, publication/recovery, DDP and deterministic resume.
    A bounded real VideoUnmask diagnostic matched 32 distinct decisions
    bit-exactly. With application index reuse disabled, preparing 128 examples
    took 16.72s through original serial reconstruction, 2.53s with the indexed
    zero-worker reader, and 1.14s with eight workers including first-batch
    startup. This is local input preparation with warm OS caches, not complete
    optimizer time or HPC throughput. The one-episode sidecar occupies 19.15 MB
    alongside the 21.79 MB original leaf shard. Evidence and limitations are in
    `docs/compact_training_hpc.md` and ignored
    `runs/hierarchy_cache_diagnostic_20261103/`. The device doctor passed all
    three precisions; the diagram was regenerated and visually inspected.

## 2026-11-05 — Efficient router architecture diagnostics

The authorized architecture screen retains fixed initial utility targets and
frozen teacher/compact policies. It trains fresh dot and nonlinear-MLP scorers,
TREE child-aware keys, task-conditioned current-token attention, and the combined
variant. All non-dot variants share the same interaction MLP. Child features are
encoded independently before symmetric fusion, retaining content/geometry
associations. Current attention has eight queries, width 128, four heads and two
blocks by default; it sees current tokens and allowed task/state/clock/budget
inputs only. Query attention is deduplicated per context during training and
computed once per replanning decision online. No full-history attention or
frontier-dependent rescoring was added.

Immutable initial-label input sidecars reconstruct exact decisions and sampled
refinements. They verify original query/candidate bytes and partition/budget/
episode metadata; original gains are untouched. Input-only reconstruction reads
current features and candidate/child records without materializing historical
teacher banks. Sidecars carry source hashes, checksummed receipts, per-context
commits and bookkeeping IDs; IDs and gains do not enter the model. Causal partial
blocks and exact leaf coverage are unchanged. New input hashes and fixed optional
training-context subsets are checked on resume.

The cache identity migration is restricted to the audited encoding-equivalent
source baseline: router_input replay is an explicit consumer exclusion;
config.py changes only validate router options; policy.py only adds a routing
input helper; runtime.py only changes load_router; analyze.py changes its routing
call; models/router.py does not produce archived evidence. These protected
model/config files remain protected against later changes. The legacy encoded
cache fingerprint remains 9cddd3ea461824003854f5b0c42595f5f1f975224d4f59ca0be72d0e1e83dc34.

The HPC launcher submits four independent CPU reconstruction tasks in the GPU
partition (one untyped GPU reserved each), plus eight fresh fits: TREE five arms,
FLAT dot/MLP/current attention. Dot/MLP can start immediately; richer fits depend
on successful reconstruction. Training defaults are one untyped GPU, four CPUs,
16 GB and two hours; reconstruction uses eight CPUs, 32 GB and two hours. Resource
limits are provisional. W&B uses chronotree-routers with explicit variant names.
No Slurm submission was performed by the assistant. Child-only arms are diagnostic
and cannot support an unmatched TREE-versus-FLAT superiority claim.

Validation: 244 focused CPU tests passed, covering direct/cache inference,
source-label replay and causality, exact optimization resume, scientific cache
identity, HPC dependency/duplicate-job handling and generated Bash syntax. The
actual-device doctor passed FP32/BF16/FP16 on an RTX 5000 Ada. Five explicitly
synthetic four-update CUDA fits passed with offline W&B tracking; this is 20 total
updates, not real-data router training. Synthetic cached-selection component
p50s ranged 1.48–3.42 ms; they are not full-policy or HPC speed claims. Evidence:
`runs/router_architecture_synthetic_gpu_20261105T152226Z/summary.json`.

A bounded real-cache VideoUnmask episode-0 replay checked 12 decisions and 48
candidate rows per reader. Current-token and TREE child features matched direct
online MemoryRecord helpers bit-exactly, and original label bytes stayed fixed.
The diagnostic used artificial zero gains; it did not estimate utility or train
on real data. Evidence: `runs/inspection/router_arch_real_inputs_20261105/report.json`.
The diagram was regenerated; Chromium opened all six pages without text overflow,
and the new router section was visually inspected.

## 2026-11-09: fixed-context noise repeatability and interpretable gain examples

At the user's request, run local inference diagnostics for label repeatability
and visual inspection, explicitly skipping small-set memorization. Prepare each
causal decision/frontier/candidate set once, then vary only the prepared noise
seed. Reuse the canonical paired velocity/final-action evaluator; retain all
signed gains. Select high/low on eight draws and assess them on eight different
draws. Include an identical-context no-op and an identical-seed replay. Compare
normalized action outputs before clipping; display clipped target TCP geometry
and separately report normalized expert error without changing label semantics.

Use the existing verified local VideoUnmask data and cached teacher evidence.
The available teacher is the exact 104110-step selected snapshot. The local
compact is 83000 steps, while W&B/provenance establishes the production label
snapshot as 90000 steps. Preserve this distinction in manifests and every HTML
page; no weight-equivalence claim is made. Local 30-context results (21 decision
times, one episode) cannot explain production generalization conclusively.

All 60 TREE/FLAT context pages remain available. Featured stable/unstable and
semantic-counterexample pages are explicitly post-hoc explanatory selections.
Source images and token bounds suggest interpretations but are not object masks
or causal feature attributions. A useful target-container refinement and a
stable table refinement that worsens expert error both occur; do not equate
teacher-agreement gain with semantic importance or task success. No model,
training, production label, benchmark protocol, or diagram architecture changes.
Measured checks and reproducible commands are in `docs/gain_repeatability.md`.

## 2026-11-09: learned-router and random-FLAT closed-loop comparison

Expose the existing parallel evaluator's learned-router path through
`hpc/evaluate.py --router-checkpoint`. Pin both weights, require a compact policy,
the matching TREE/FLAT router family, and exact policy SHA256 provenance. Include
the router hash in named-plan identity; resume uses immutable snapshots even
when original files advance. Keep random selection mutually exclusive with a
learned router. An explicit `--wandb-project` overrides both checkpoint and site
settings so these comparisons can stay in chronotree-routers.

Use the retained FLAT-dot 50k checkpoint (51.98% label-ranking accuracy) with its
exact 90k compact, against random FLAT on the same seeds, budget and action
execution protocol. The 52.33% peak at 2k was not saved; do not claim that we
can evaluate that exact peak. No change to architecture, training or labels,
and no Slurm submission or measured closed-loop result in this implementation.
Commands are in `docs/router_architectures_hpc.md`.

## 2026-11-09: target-cue resolution intervention

Replace the previous interpretive shortcut (useful refinement near a covered
container) with a direct observed-cue resolution diagnostic. Use the exact 90k
compact checkpoint newly transferred from HPC. Define the reveal interval and
blue/red spatial regions from observed RGB before comparing predictions. Keep
the full causal archive and identical token budgets for six resolution arms;
protect the reveal subtree for a coarse control. Use fixed noise draws and
measure complete physical target-path displacement as well as normalized action
changes. Include full teacher and current-only references separately.

The actual visible-target refinement makes only millimetre-scale changes in this
one scene. Coarse summaries retain the information, so this is not evidence that
history is irrelevant. Covered-region reallocations can produce larger adverse
changes; preserve all results rather than selecting only visually attractive
examples. No training or production sampling changes. The implementation and
measured scope are recorded in `docs/gain_repeatability.md`.

## 2026-11-09: counterfactual target appearance in conditioning video

At the user's request, swap saturated blue/red appearance consistently in both
cameras and canonical point RGB across all retained reveal frames. Preserve
observed geometry and sampling, recompute complete frozen CLIP maps, then rebuild
historical leaves and summaries. Restrict the primary diagnostic to reset so the
current robot pose does not already encode an expert approach to the old target.
Fix all selection IDs and pair Gaussian noise; include the full teacher and four
compact readers. The appearance masks are explicitly diagnostic and not learned
inputs. Original expert actions are not labels for the changed target.

The verified input changes reach 80 cue leaves but cause no intended target
redirection in the first chunk. Keep the claim limited to this scene/phase and
show every paired draw. No training, benchmark scoring or new router fitting is
authorized or performed by this diagnostic. Measurements and commands are in
`docs/gain_repeatability.md`.

## Read-only choice observations in ordinary VideoUnmaskSwap — 2026-11-09

Use the standard OnlinePolicy/run_episode path with untouched original histories
for the ten-configuration check. Diagnostics observe actors only after actions
and never enter policy Frames or conditioning. The actual requested actors in
the pinned task are `selected_bins` in order, not its unrelated `target_bin`
attribute. Report grasp contacts separately from lifts and official success; a
brief contact alone is not successful selection. Exclude automatic terminal
observations, which can hide the instant a wrong pickup crosses the failure
height; official outcome and prior grasp contact remain valid. Preserve all
planned episodes in the denominator and retain every video.

## Paired teacher history-use diagnostics — 2026-11-09

Use the selected full-history teacher at step 104110 on fixed official validation
indices 0–3 for SwingXtimes, VideoRepick and VideoPlaceOrder. These tasks were
chosen from earlier teacher results before this comparison; no seed search is
performed. Four reads share checkpoint, current encoder, goal, clocks, flow
noise protocol and execution settings: FULL, conditioning erased, execution
erased and CURRENT (the same teacher with no history read, not a separately
trained model). The simulator always plays the original conditioning video;
erasure changes only the action head's archive read. All 48 planned rollouts
remain in the denominator, including failures, errors and timeouts.

Record exact reset-input fingerprints excluding only random event UUIDs. A
read-only observer saves goals, task-state/actor diagnostics and trajectories
without modifying reset/step objects or calling potentially mutating predicates.
At five fixed decision indices on FULL trajectories, shadow decodes share the
current observation, text, clocks and exact flow noise. Their unmodified replay
must match the actual actions; probes preserve all global and policy RNG state
and never execute counterfactual actions. Closed-loop trajectories can diverge
after the first different action; fixed-current probes isolate that distinction.

A separate four-rollout Swing follow-up keeps every conditioning leaf and only
the latest two complete execution blocks plus the pending prefix. It selects
already encoded complete blocks, preserving local contextualization and all
current/goal/clock/noise inputs. The four matching FULL results/videos are reused
with hashes and configuration checks, rather than rerun or counted as new
simulations. Both reports preserve all cases and link complete raw JSON/video.

History deletion/windowing changes the model's input distribution and token
count. Success differences show dependence under these interventions, not proof
of abstract counting, semantic target tracking, or non-Markovianity. Distinguish
pickup/control failures from incorrect target choices and task-phase failures.
No core model, training configuration or production evaluation protocol changes.

A final four-rollout Swing control preserves the full leaf count, all encoded
payloads and geometry as a multiset, and all original time slots. It permutes
execution payloads across those slots using the existing `permute_execution`
definition. This tests content-to-time association, not token-order sensitivity.
The intervention is after block encoding: local temporal information already
inside a latent is not removed. Matching FULL results are again reused. This
control avoids the deletion controls' token-count confound, but its scrambled
encoded observations are still not a physically realizable history.

## Resume-safe teacher save cadence and allocation walltime — 2026-11-10

The requested 72-hour teacher continuation must retain its existing optimizer,
LR floor, sample order and W&B identity. Add runtime `--checkpoint-every` to
policy training and the planner rather than editing `training.checkpoint_every`,
which is part of strict checkpoint provenance. An explicit override controls
rolling recovery frequency and retains numbered snapshots at global optimizer
step multiples. Original candidate and checkpointed-stop saves remain enabled.
Record the runtime policy separately in checkpoints, manifest and W&B summary;
do not change model/training hashes. Without the flag, existing save behavior
is unchanged. Repeating the flag on subsequent allocations preserves the chosen
cadence; it can also be changed safely on resume.

Add planner `--walltime` with explicit precedence over the site file. Reuse the
existing B200 site (`aiq`, generic `gpu:4`, 64 CPUs, 128G), overriding only the
allocation time and runtime saving. Resume from the original run's saved config,
not current inherited defaults. Existing accepted teacher/cache/label snapshots
are immutable and remain separate from the advancing original training run.

111 focused CPU tests pass across checkpoint cadence, continuation, logging and
planner behavior. Synthetic checks include two-rank checkpoint-stop/resume and
bit-identical weights, optimizer, scheduler, scaler, RNG and sample position
after changing cadence across the original schedule endpoint. Existing candidate
bytes and W&B identity are preserved. A read-only dry-run using the actual synced
104110 teacher checkpoint verified four GPUs, 72 hours, 20k cadence, original
1e-5 LR floor and generated Bash syntax. Evidence is under
`runs/inspection/teacher_resume72h_20261110/`. Hardware doctor passes on the RTX
5000 Ada; diagram regeneration changes only the training source fingerprint.
No real-data training or Slurm job was submitted.

## Input-preserving compact loader optimization — 2026-11-11

The three 140k-teacher utility students retain their original training data,
samplers, action/noise schedules, optimizer state and 100k endpoints. Live
S_STD/S_STAGE telemetry showed sampled mean step times of about 1.76/1.93 seconds,
with maximum-rank input waits about 1.72/1.88 seconds. Worker read/selection
times overlap across processes and must not be added to per-step walltime.

Each decision now reuses its validated FLAT archive/selection arrays when
hydrating tensors. Reuse checks index identity, causal roots and canonical leaf
order; no episode-wide decision view is reused across prefixes. Immutable
episode index caching increases from four entries / 128 MiB to 32 entries /
256 MiB per worker. Sixteen workers on each of two ranks therefore have at most
8 GiB of retained index arrays/strings collectively; this is not a bound on
total worker RAM or HDF5 internal caches. Geometry loads only when needed and
is present before any spatially balanced template route. Lazy/eager reads must
produce identical selected tokens, singleton handling and residual reductions.

Compact launchers default to runtime `--prefetch-factor 2`, permitting 32 queued
or preparing microbatches per rank with 16 workers. Results remain ordered and
future prefetched examples remain disposable at a checkpoint boundary. The
override is recorded separately from the unchanged saved configuration. W&B's
historical config may still show `training.prefetch_factor: 1`; the resolved
summary `training/loader_prefetch_factor` is 2 and actual rank capacity is 32.
Explicit `--resume --upgrade-loader` authorizes this reviewed source transition,
while proving configuration, dependencies and GPU world size are unchanged.
It does not enable a constant-LR tail or reset the optimizer. All selected job
receipts are checked inactive before a submitted replacement group is rendered.

Independent pristine-HEAD comparisons pass on 360 contexts: 80 synthetic and
40 real VideoUnmask decisions for each student. Each comparison covers 8,973,382
tensor elements, all selected record fields and ordering, targets/masks, clocks,
state, FM noise/time and audit metadata. Both warm-index and disabled-index-cache
conditions are bit-exact. The real diagnostic uses an existing 104110-teacher
cache, not the remote full 140k cache, and performs no training.

For 40 real decisions with index reuse disabled (filesystem caches not flushed),
S_STD preparation took 1.272 -> 1.008 s, S_STAGE 1.599 -> 1.437 s and S_PACKET
1.603 -> 1.465 s. Logical reads fell about 14% for S_STD and 8% for the other
arms. Warm one-episode gains were smaller. These bounded timings do not estimate
HPC throughput, exercise 1600-episode cache reuse, or measure the queue-depth
benefit. Reports and a repeatable diagnostic are under
`runs/cache_checks/loader_upgrade_20261111/` (ignored generated artifacts).

Focused CPU checks passed for context selection, cached input assembly,
hierarchy invariants, launch preflight and runtime-option validation. Six
integration checks include queue-depth 1 -> 2 checkpoint resumes on two CPU
DDP ranks: model, optimizer, scheduler, scaler, RNG, sampler and provenance
match uninterrupted training. A fake-W&B resume check preserves the run ID.
Ruff, documented Bash syntax and architecture snapshot/XML checks passed.
The regenerated HTML was opened in Chromium and the compact-worker section
visually checked; the screenshot is `compact_pipeline.png` in the report folder.

The protected encoder-cache source fingerprint is unchanged, so neither leaf
cache construction nor hierarchy preprocessing must be repeated. The teacher
diagram records the runtime queue and index bounds separately from model
architecture. The RTX 5000 Ada doctor passed FP32/BF16/FP16 computation. No HPC
job was stopped or submitted during implementation.

## Compact-student inspection and label-usefulness screen — 2026-11-12

The user is transferring the latest three utility students and requested a
reusable local workflow focused on meaningful router supervision. Use a new
`scripts/inspect_students.py` coordinator, rather than sending compact weights
through the teacher-only FULL inspection. Audit transfer hashes, tensor
integrity, stage, optimizer/sample boundaries and canonical S_STD/S_STAGE/
S_PACKET labels. Sharing freshly encoded evidence requires equal frozen
encoder/text/normalizer tensors and the same teacher dependency. An optional
teacher must be that exact dependency; the locally available older teacher
cannot stand in for the accepted 140k parent of the new students.

Primary local labels are raw masked expert-FM gains. Preserve the existing
gain-blind TREE/FLAT candidate constructors, exact leaf coverage, residuals,
causal pending blocks and fixed token costs. Use eight discovery and eight
confirmation noise/time draws, shared across readers/candidates/students.
Discovery selects; confirmation measures. Preserve signed gains, ties,
reversals, within-state noise variation and numerical floors. Summaries average
within states and episodes; two local episodes supply no population confidence
interval. Capability inputs and history erasures are separate controls, with
their out-of-distribution and coverage changes explicitly identified.

Generated-action witnesses use fresh shared Gaussian seeds and eight integration
steps. Common early/late cases are selected before losses; within-state best/
worst/random alternatives use discovery measurements only. Self-contained HTML
shows actual current points, historical support metadata, expert/generated TCP
paths and executed-prefix versus tail differences. Forward kinematics does not
establish contact or success. Default utility and reset-viewer stages are
bounded; optional button and expert-prefix stages use actual compact readers,
save videos and keep simulator/infrastructure errors distinct from outcomes.
Training-scene compact selection is confined to an explicit inspection-only
factory; production validation guards and legacy FULL defaults are unchanged.

Checkpoint, source, assets, protocol and completed artifacts are sealed for
resumption. Interrupted unpublished simulator attempts are preserved separately;
published failures/errors are not silently rerun. A time bound stops child
process groups and leaves completed evidence available for partial reporting.
The workflow is exploratory and does not replace the full held-out HPC utility
study, train a router, alter student endpoints or claim recipe superiority
from unequal update counts.

Verification: 154 focused CPU checks pass, including existing refinement,
handoff and inspection regressions. Ruff and architecture snapshot/XML checks
pass. Bounded GPU checks with the old 90k compact weights exercised utility
with and without the exact old teacher, both generated-action readers, and
resumption with unchanged saved arrays/measurements. A separate real state
contained 33 conditioning frames and 49 execution-history frames (one pending
execution-block frame). Maximum observed serial/batched loss discrepancy was
1.01e-7; unchanged-context predictions were identical. A real reset viewer and
one-command compact handoff also passed. These are implementation diagnostics,
not findings about the incoming checkpoints. Device doctor passed FP32/BF16/
FP16; no new long evaluation, training, download or HPC submission occurred.

## Frozen utility measurements on B200s — 2026-11-14

Run the first common development comparison at the declared 95k snapshot of
S_STD, S_STAGE and S_PACKET. S_PACKET stopped near 96k; using all three 95k
snapshots preserves equal training exposure without redefining the 100k primary
endpoint or consuming reserved confirmation. The existing panel and all cached
representations remain unchanged. Capability contexts are already included by
the measurement worker. Generated-action diagnostics follow the frozen results.

The HPC launcher now accepts typed GPU requests and can reconstruct the study's
exact committed runtime using `--study-source`. The source archive is isolated
under ignored generated files, verified against the original manifest's complete
Python source hash and a sealed file inventory. This is not a source-check
bypass or a resealed panel: student bindings and original dependencies remain
intact. A dirty source revision that cannot be reconstructed fails explicitly.
The current launcher pins its identity separately from the measurement runtime.
There is no branch/worktree change, encoder edit or dataset regeneration.

Use four independent one-B200 tasks per student on `aiq`, eight CPUs and 64 GB
per task, with a four-hour bound. Worker limits follow the requested allocation
with twelve minutes of headroom, and partial rows remain resumable. Queue checks
for resumption use the current user's complete queue, including active arrays,
instead of treating purged completed job IDs as scheduler failures.

Verification used CPU-only synthetic provenance/launch fixtures and frozen-study
regressions: 85 tests passed, Ruff and unchanged architecture checks passed.
No workstation GPU was used, and no cluster job was submitted. Actual full-panel
B200 throughput remains unmeasured. Commands, outputs and progress checks are in
`docs/refinement_utility_b200.md`.

## Capped-gap preference weighting — 2026-12-04

Add the requested one-arm TREE preference diagnostic on the existing S_STD95k
labels. It starts from the same initialization and uses the same candidate
stream, optimizer and 20k budget as the completed unweighted baseline. The only
fitting change is a capped, normalized weight from the within-context absolute
discovery gain gap. Its 75th-percentile scale uses informative fitting pairs
only; no development or confirmation data affects weights or gradients.
Harmful/ordinary comparisons stay included and full held-out evaluation stays
unweighted. The q75 scale, fixed clipping limits, weight statistics and immutable
protocol are recorded. Original unweighted manifests retain their exact shape.

The separate launcher verifies and pins the completed baseline under its old
runtime, then exports committed new code for one B200 job. An optional source
checkout lets the user keep running evaluations' main checkout unchanged;
their source checks are not weakened. No existing checkpoint is relabeled or
continued under changed loss semantics. This is a TREE-only ablation and cannot
establish a matched TREE advantage. Local verification is CPU synthetic; no
cluster submission or real-data performance result is claimed. Commands and
the exact loss are in `docs/utility_router_gap_weighting.md`.

## Router-only PPO pilot — 2026-12-04

Implement the user's newly authorized on-policy follow-up separately from the
supervised utility studies. The default warm start is TREE regression, expanded
labels, 20k fitting steps, with its exact S_STD95k compact policy frozen. PPO
changes only the existing packet actor and a 128-hidden-unit query-only critic.
Success is the simulator's terminal 0/1 reward; there is no privileged input or
task-specific shaping. Gamma=1 avoids penalizing a trajectory merely because its
history needs more packet decisions. Singleton decisions have no actor/entropy
loss; their value targets remain valid.

Preserve the accepted budget and action timing, original candidate generation,
causality and exact coverage. A synchronous round stores actual on-policy pools
and behavior probabilities and verifies them before updating. Training episodes
come only from the sealed permitted training pool. Commit optimizer/actor/critic
and RNG state each round; resume partial collections using the same immutable
actor and episode roster. Retain outcome summaries; delete raw feature buffers
only after a durable round commit to bound storage. Policy/infrastructure errors
abort collection rather than selecting easier replacement episodes.

Use a distinct checkpoint schema with student/teacher/initial-router identities
and explicit PPO provenance. Existing evaluation dispatch supports these actors
without treating them as supervised credit-target fits. The fixed final actor,
initial actor and random packet controller share a matched validation protocol.
The teacher diagram is unchanged: its encoders, token metadata, context and flow
head have not changed. The only online-policy extension is a guarded training-
split routing-controller hook. See `docs/router_ppo.md`; CPU diagnostic checks
are recorded in `docs/status.md`. No RL performance result is implied.

## Utility lock recovery preserves the frozen runtime — 2026-11-15

Fix shared measurement identity initialization to wait for sibling shards,
without relaxing identity equality or allowing concurrent duplicate workers.
The observed `BlockingIOError` occurred outside the worker receipt handler;
missing receipts were therefore possible despite a correctly sealed experiment.
Actual CPU process-contention tests cover successful serialization, rejection
of different identities, and retained duplicate-worker rejection.

Keep the existing 140k-teacher panel's archived scientific code unchanged.
Its retry uses the same four worker assignments with one concurrently running
task per student, recorded in a fresh generated launch plan. Concurrency and
node exclusion are allocation controls only: commands, original manifest,
checkpoints, causal contexts, candidate/noise identities and output paths stay
the same. Completed state files are reused. This bounded recovery avoids a
source compatibility exception merely to repair orchestration; future studies
use the corrected shared-lock implementation directly.

## A2A attention and rollout telemetry, December 7

The step-10 attention probe on a trainable tokenizer reads per-point CLIP descriptors on a background thread. We allocate its pinned CPU staging buffers outside inference mode so the thread can write padded frames. A real VideoUnmask CUDA check exercised both reader families at two successive probe intervals. The source migration pins the original and fixed revisions and matches the teacher and training configuration before resuming.

Closed-loop success is indexed by the student checkpoint. Episode completion during a phase is indexed by the current training step. Keeping these as separate metrics preserves the meaning of the matched 200-episode scores while making a long-running evaluation visible. The first TREE cycle took about 15 hours 36 minutes. [Measured results and recovery commands](single_reader_students.md#what-took-five-hours-in-the-step-2000-tree-evaluation)

The periodic router fit now targets 16,000 labeled candidate refinements per student snapshot. With the 16 benchmark tasks this gives 1,000 labels per task, drawn only from fitting episodes. TREE and FLAT share the ordered decisions, draw seeds and number of candidates per prefix stratum at a matched history budget. The sampler fills each quota before training and reports an error if it exhausts a fitting pool. Selection never uses the measured gains. The router trains for the same 10,000 optimizer updates, with the 5,000-update checkpoint taken along that trajectory. The new evaluation results and best pairs have their own directory and retain the original one-evaluator concurrency limit.

## December 7 · Separate student training from router evaluation

The original 512-token TREE cycle spent 15h36m fitting and evaluating one student snapshot. Student training now evaluates random candidate packets only, at most one asynchronous 200-episode panel at a time. Both the training control and the offline control use the packet controller's eligible regions, costs and seeded choices. This lets a later sweep reuse a verified training result at the same student step. A missed random evaluation stays missing unless the sweep explicitly requests it.

Every 10k updates the trainer retains the student checkpoint. The dedicated sweep fits one router per numbered checkpoint on 16,000 training labels and evaluates the 5k and 10k endpoints on the same validation roster. It logs the two score series and available random results in one evaluation run per student, indexed by student step. Each endpoint selects its best paired student and router by validation macro success. [HPC workflow](single_reader_students.md#evaluate-saved-checkpoints-on-dedicated-gpus)

The CPU suite passed 2,301 tests and skipped five that require CUDA or a prepared real-data subset. An offline W&B SDK check recovered all three curves and their student-step axis across two invocations with the same run ID. The dedicated four-B200 workflow still needs a cluster run.

## Shared packed arrays for the frozen history reader

On the 512-token frozen TREE and FLAT students, mean slower-rank batch waits were 0.469 s and 0.673 s across approximately 1,100 consecutive W&B updates per reader. Actual elapsed time per update was 0.509 s and 0.705 s. Each GPU already had 16 ordered workers and up to 32 batches in flight. We added an opt-in, directly indexable representation of immutable hierarchy node columns. Each worker maps one file per task so the OS can share resident pages. Small category dictionaries and fixed-width node IDs retain exact strings and tiebreaks. Unselected FLAT residuals still use the original reduction order and actual selected masks. The raw demonstrations, the teacher and the original hierarchy retain their existing identities.

The HPC campaign first publishes the task shards, then benchmarks HDF5 and packed arrays in the two frozen student loaders at 16 and 24 workers per rank. Wall time, waits and sampled memory are measured per case. The new reader and worker count are runtime options on resume. The two-rank synthetic stop/resume check switches the backend and worker count mid-run and verifies identical model, optimizer, scheduler, sampler and RNG state.

On the existing 104110-step teacher’s VideoUnmask cache, 40 distinct decisions at budget 512 had identical current and historical tensors across both backends. Six alternating warm CPU passes gave median TREE context-preparation time 0.745 → 0.106 s and FLAT 0.389 → 0.205 s across those decisions. The packed binary for this single episode is 17,749,854 bytes. Spawned workers also matched the original batches. These timings do not predict full-cache HPC throughput. [HPC workflow](single_reader_students.md#benchmark-the-frozen-history-reader)

The full CPU suite passed 2,316 tests and skipped five requiring CUDA or the prepared real-data subset. The device doctor passed on the local RTX 5000 Ada. The architecture snapshot and six-page diagram layout checks passed. The full 140k cache conversion, cluster throughput and winning worker count still require the HPC comparison.

## 2026-12-08 · Stage CLIP descriptors for students with trainable tokenizers

B200 pilot 93912 saved 11.51 seconds per optimizer update on TREE-512 after a 42.3-minute copy. We added an allocation-time option that shares the verified CLIP files among colocated jobs. Geometry, teacher initialization, sampling and the learned tokenizer still use the existing training path. The ten measured post-warmup updates justify trying staging in production. Sustained throughput and H200 timing remain open. [Pilot results and production command](single_reader_students.md#run-the-four-trainable-tokenizer-jobs-with-node-local-clip-descriptors)
