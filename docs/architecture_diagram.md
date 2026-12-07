# Interactive teacher architecture

Open [teacher_architecture.html](diagrams/teacher_architecture.html) in a browser,
or open [teacher_architecture.drawio](diagrams/teacher_architecture.drawio) in
draw.io Desktop or [diagrams.net](https://app.diagrams.net/). Download the files
first if your repository browser displays their source. The HTML embeds the
diagram and loads the official viewer from diagrams.net, so its viewer needs
internet access; the native `.drawio` file can be opened in draw.io Desktop offline.

The diagram was opened through the official
[draw.io MCP](https://github.com/jgraph/drawio-mcp) `open_drawio_xml` tool. No MCP
installation is needed to view or edit the saved diagram.

## Reading the diagram

Use the six navigation tabs at the top of a page, or the viewer's page selector.
Hover over the diagram to reveal the toolbar. Zoom, drag to pan, and hover over
blocks for source references and implementation notes. Linked blocks open a more
detailed page. The toolbar also offers layers and a larger lightbox; the lightbox
offers editing in draw.io. The optional **Reading notes** layer
contains explanatory cards; hiding it leaves the main architecture visible.

| Page | What it shows |
|---|---|
| Overview | How one causal decision becomes historical/current evidence and then a predicted action chunk. |
| Encoders | Prepared point sampling and center indices, point and edge MLPs, Gaussian pooling, historical event branches, and the byte-level text Transformer. |
| Action decoder | Query projections, each residual attention/FFN sublayer, and the distinction between training flow matching and inference Euler integration. |
| Context & size | The shared metadata adapter, current auxiliary branches, valid versus allocated context lengths, parameter counts, and core batching settings. |
| Frozen vision | The shared frozen CLIP feature path, source-pixel correspondence/cache, matched FV-Prop versus FV-NoProp state-input paths, teacher descriptor I/O, compact-policy cache workers, and the separate expert-utility router pilot. |
| Current only | A separately trained current-visual-and-goal policy, with no history, numerical robot state, previous commands or clock inputs. |

Blue blocks represent visual/history processing, teal represents state and
current evidence, violet represents goal text, and amber represents action
decoding. Boxes are computational stages, and arrows carry tensors or features.
This is an architecture diagram, not a sampled point cloud, a particular task
episode, a measured GPU trace, or a visualization of trained attention weights.

The scope is the **full-history teacher** in `configs/teacher.yaml`. Its encoders
and action decoder are trained from scratch; exact parameter counts appear on
**Context & size**. All causal fine leaves are retained; the compact-reader budget
does not cap teacher history. Stacking decoder blocks does not imply stacking
graph-convolution layers: the visual encoder uses one local
edge-MLP and Gaussian pooling stage, while the decoder applies attention between
action queries and the resulting context. Spatial centers are samples of observed
points, not semantic robot keypoints. Their deterministic selection is separate
from learned visual features and Gaussian pooling.

`B` denotes examples in a device's current pass; `Hc` and `He` count available
conditioning and strictly past execution frames. Padding is masked throughout.
The parameter table counts the model itself; the memory estimate explicitly
excludes potentially large history activations, temporary workspaces and CUDA.
Training settings describe core repository defaults, not a live HPC run or an
arbitrarily overridden generated job configuration.

Section 8 on **Frozen vision** describes the separate expert-utility router
pilot. Its query includes current visual tokens, task text and summaries of the
currently selected history; its candidate describes a feasible refinement region.
The same small MLP is fitted to immediate or completed-packet expert-FM gains.
Both can select whole equal-cost packets in the matched comparison. The router
refreshes its query after each allocation and records topology scans and payload
work; it does not inherit the original heap controller's O(B) search claim.
Expert actions and diffusion noise are supervision only, never router inputs.
The teacher and compact action head remain frozen. See
[the launch and interpretation guide](utility_router_pilot.md).

Section 9 shows the single-reader compact students. All use
XYZRGB points with frozen OpenAI CLIP RN50 layer1 descriptors from the front
and wrist cameras. The frozen-tokenizer students start from the accepted teacher and use its cached
encoder outputs. Teacher-initialized students can also update the visual projection and point-cloud
tokenizer together with the policy, using random TREE or FLAT reads at 128 or 512 historical tokens.
Their task encoder stays frozen and their rollout uses the tokenizer from the same student snapshot.
The scratch students read the per-point descriptors during training
and learn their own 256 → 128 projection, point-cloud tokenizer, goal encoder
and action policy. Their random TREE frontiers use a fixed history budget of
128 or 512 tokens, depending on the job. Each frontier partitions freshly
encoded visual leaves. Gradients pass through each region mean to the tokenizer
and descriptor projection. The CLIP backbone stays frozen during rollouts as well.
Each specialist validates with random packets during training. A separate sweep
fits a router for each saved student checkpoint and evaluates its 5k and 10k
endpoints on the same 200 validation episodes. Its optional random control
uses the same candidate packets, student snapshot and reader family.

The core teacher runs for 100,000 optimizer updates with effective batch 256.
Its microbatch setting of 64 is a per-device maximum: four GPUs use 64 decisions
each in one pass per update, while one GPU accumulates four passes of 64.
Historical encoder blocks are processed in batches of up to 128.

The core configuration enables `model.condition_on_previous_joint_commands`.
Setting it to `false` zeros the seven previous commanded joint targets in both
the current state MLP and every historical event token. The previous gripper
command and its availability flag remain, as do measured joint positions, TCP
pose and measured gripper state. Unavailable commands at reset or in the
conditioning video are still masked. Serial, packed training and live rollout
paths use the same setting. The ablation preserves the 24-value current input,
the nine-value historical command input, token counts and action targets; it
does not require preparing the geometry again. This is an optional experiment,
not a change to the core defaults shown by the diagram.

The **Action decoder** page also labels the optional
[`teacher_b200_b128_m8_blocks32_no_previous_joint_commands_h32.yaml`](../configs/teacher_b200_b128_m8_blocks32_no_previous_joint_commands_h32.yaml)
experiment. It predicts 32 consecutive commands while still executing four
before replanning at the same native control cadence. Its action tensor is
`[B, 32, 8]` and its learned position table is `[32, 256]`, giving 6,102,794
parameters (4,096 more than the core teacher). All observation encoders and
causal history boundaries remain the same. This fresh run retains the ablated
teacher's effective batch 128, microbatch eight per GPU, encoder block batch 32,
learning rate 0.0001 and 100,000 updates on four B200s. Prepared frame geometry is
reused; targets and terminal masks are assembled for the configured horizon.
The main diagram and its core parameter table remain the 16-action default;
the JSON snapshot records the longer-horizon variant separately.

For a separately recorded validation experiment, `stmem.evaluate
--execute-actions N` overrides how many predicted targets are executed before
replanning, using the existing checkpoint. It preserves the learned weights,
predicted horizon, action/observation sampling, and checkpoint's default
configuration. The explicit override must be between one and the predicted
horizon and is rejected for the official test split. Effective execution is
recorded in the evaluation manifest and checked when resuming.

The decoder page labels this separately from every training recipe. Eight
executed targets mean eight native 20 Hz steps (0.4 seconds) for a 20 Hz policy,
or sixteen native steps (0.8 seconds) for the 10 Hz policy. The latter holds
each target for two simulator steps; it does not interpolate. The diagram's
default execute-four/execute-two labels still describe the saved configurations.

The **Action decoder** page also records parallel validation through
`hpc/evaluate.py`. One allocation launches independent policy-and-simulator
processes, with four GPUs and four workers per GPU by default. Each worker has
its own causal history and model copy; this does not batch different episodes
through the encoder or allow attention between them. CUDA UUID assignment and
physical PCI verification keep each worker's inference and rendering on the same
allocated GPU, while disjoint CPU affinities bound simulator and model threads.
Four fixed validation episodes per task, one aggregate W&B run and a global video
cap describe the evaluation workload, without changing trained tensor shapes or
action cadence. Replicated memory and throughput must be measured on the target
hardware. See [parallel evaluation](parallel_evaluation.md) for the workflow.

The decoder page also describes the optional attention diagnostics. Every ten
optimizer updates by default, fixed training-scene probes generate action
chunks from fixed noise and measure cross-attention at the final Euler
evaluation (`u=7/8` for eight integration steps). The telemetry distinguishes
current visual/state, goal/clock and historical visual/event tokens. It reports
group mass, token-count baselines and normalized conditional entropy, computed
within each head before averaging. This instrumentation does not add model
parameters or change the decoder's SDPA computation. Its interval is a runtime
logging control, independent of checkpoint architecture/training hashes.

## Frozen-vision experiment

The fifth page describes the separately configured
[`teacher_fv_prop.yaml`](../configs/teacher_fv_prop.yaml) and
[`teacher_fv_no_prop.yaml`](../configs/teacher_fv_no_prop.yaml) experiments. The
four earlier pages continue to document the core XYZRGB defaults and the
existing H32 variant.

Both new arms attach the same **frozen OpenAI CLIP RN50 layer1 descriptors** to
each selected point. Front and wrist RGB images are independently normalized
at their native 256 × 256 resolution, without crop or resize. The frozen
three-convolution stem and first residual stage produce 256 × 64 × 64 feature
maps per camera. Features are sampled from the point's original observing
camera at its saved pixel coordinates. Selection, center placement and
geometric neighborhoods still use the original XYZRGB/XYZ contract.

Each 256-value raw descriptor is stored in an FP16 sidecar before the trainable
LayerNorm and 256 → 128 projection. The point MLP receives 134 values: XYZ,
RGB, and the projected descriptor. Gaussian pooling, metadata, all visual
quotas and causal history boundaries remain the same. The frozen RGB encoder
has 244,576 parameters outside the policy optimizer; live evaluation executes
it once per available observed frame, while training reads aligned sidecars.
The cache contains 1 MiB of contiguous, uncompressed descriptor payload per full
2,048-point frame, so full-data cache size and I/O throughput must be measured.

The training I/O section distinguishes lightweight row references prepared by
DataLoader workers from the actual raw descriptors. Each training rank has a
bounded background descriptor queue; CUDA execution uses reusable pinned CPU
buffers and a separate copy stream. The current consumer waits for its own
copy before encoding it. Reading a later chunk early does not expose its frames
to an earlier decision: the packed row indices and strict causal history masks
are unchanged. GPU descriptors needed for projection gradients remain valid
through backward. Trainable projections and full-history activations are not
cached by this pipeline.

`STMEM_FEATURE_PREFETCH_CHUNKS` defaults to two; zero selects the synchronous
path. Optional `STMEM_SCRATCH_ROOT` staging changes the physical sidecar location
through `STMEM_FEATURE_CACHE_ROOT`, after verification. It does not change cache
identity, model parameters, scientific configuration or resume compatibility.
The diagram records these as runtime I/O controls, separate from model batching.
See the [HPC workflow](frozen_vision_experiment.md#5b-descriptor-prefetch-and-optional-node-local-staging)
for the directory and restart procedure.

The same page separately labels **later Stage P compact adaptation**. Its cache
contains the selected teacher's learned leaf/current/text encodings, rather than
the raw CLIP sidecars used during teacher training. CPU workers read lightweight
decision metadata and targets. A separate CPU preprocessing job stores deterministic
parent summaries and indexed topology from the existing encoded cache, including
the separate causal prefix variants. TREE/UNIFORM traverse that topology before
gathering selected payloads; FLAT reads leaves and computes selection-dependent
residuals without constructing trees; CURRENT skips historical feature payloads.
Context sampling and budgets remain variable with the original RNG sequence.
Only contiguous selected context
tensors, masks and metadata cross the worker boundary; recursive tree objects and
raw point-cloud histories do not. Sixteen workers per GPU and runtime prefetch
factor two allow up to 32 queued or preparing microbatches per GPU, returned in
the original order. This runtime override leaves saved training configuration
and checkpoint provenance unchanged. A bounded episode-metadata cache avoids
repeated reads; each decision reuses its FLAT selection. Geometry is loaded
before any route requiring spatial balancing. Causal roots, partial prefixes,
residual reduction order and context sampling stay identical.

The GPU trains the same shared metadata adapter, clock and flow decoder, with
the original masked context assembly and mass bias. Visual and text encoders
remain frozen. Defaults are two GPUs, 64 CPU cores, effective batch 128 and
microbatch 32 per GPU, with two accumulation passes per rank. The teacher's
full-history path remains distinct: these workers do not truncate teacher or
compact history, alter causal availability, or change exact TREE/FLAT coverage.
See [compact training](compact_training_hpc.md) for the fresh-run commands.

**FV-Prop** retains measured state, with one current state token and one event
token per historical frame. **FV-NoProp** removes those tokens entirely,
including historical end-effector anchors/bounds that otherwise reveal robot
state through metadata. Both arms disable all preceding command inputs:
joint targets, gripper command and the availability indicator. No freed event
slot is reassigned to visual evidence. Goal, clocks, visual spatial/time/source
metadata, visible robot pixels and calibrated geometry remain; metadata is a
possible later ablation.

The maximum valid contexts are `33 × (Hc + He) + 35` for FV-Prop and
`32 × (Hc + He) + 34` for FV-NoProp. Masked tensor padding is not counted as
evidence. Both retain H32, execute-four, effective batch 128, microbatch eight
per GPU, encoder block batch 32, LR 0.0001 and 100k updates, with comparison
checkpoints at 25k, 50k and 100k. Common modules initialize in the same order;
inactive state/command modules remain stored for that initialization contract
but have gradients disabled and do not consume optimizer state.

FV-Prop has **6,100,618 active trainable policy parameters** and FV-NoProp has
**5,892,746**; both serialize 6,168,970 policy parameters, excluding the external
frozen CLIP encoder. The JSON snapshot records total, active and inactive
parameters separately. Their comparison measures the effect of removing
explicit state under a common frozen visual representation; it does not isolate
the benefit of pretraining. Optional `current_only` keeps current measured state
and removes historical measured state, but it is not a third required run.

The optional 10 Hz variants are recorded separately as
`teacher_fv_prop_10hz.yaml` and `teacher_fv_no_prop_10hz.yaml`. Their separate
section on the frozen-vision page retains eight **sampled frames per block**,
not a window of eight blocks. It keeps source-local frames 0, 2, 4, … with their
original timestamps and still provides 32 centers per retained frame. The H16
decoder predicts targets held for two native 20 Hz simulator steps each;
execute-two therefore replans after four native steps. Conditioning/execution
remain separate and current stays outside history. Prepared point clouds and
CLIP sidecars are reused. The four earlier pages and the baseline H32 section
retain their original cadence. The JSON snapshot records both optional cadence
configurations and their parameter counts explicitly.

## Current-observation-only diagnostic

The sixth page describes
[`teacher_current_only_fv_no_prop_10hz.yaml`](../configs/teacher_current_only_fv_no_prop_10hz.yaml),
a fresh experiment with `model.history_mode: none`. It retains the frozen
CLIP-augmented current visual encoder and the same conditional flow decoder.
The decoder sees at most **32 current visual tokens plus one goal token**.
There is no historical block encoding, event encoder, current state MLP or
clock projection. All previous commands and numerical proprioception are
excluded. The current metadata adapter retains observed spatial geometry and
constant token type/resolution fields; its four absolute/relative time fields
are fixed to zero. Visible robot pixels, depth and camera calibration remain.

The loader reads the current prepared frame and its aligned descriptors,
instead of loading entire historical point-cloud prefixes. Online execution
retains only the latest observation and skips conditioning-video encoding.
Training targets still use the same verified action alignment and masks.
The recipe predicts 16 absolute joint/gripper targets at 10 Hz, executes two
targets (four native 20 Hz simulator steps) before replanning, and uses effective
batch 128 with microbatch 64 on each of two H200s. The proposed allocation does
not constitute a measured H200 memory or throughput result.

There are **5,887,881 active trainable policy parameters**, plus one inactive
temporal-bandwidth scalar and the external 244,576-parameter frozen RGB encoder.
The full-history core and frozen-vision parameter counts remain unchanged.
This deliberately discards the reference video and episode history that some
RoboMME tasks require, so it is a visual-grounding diagnostic, not a replacement
for the full-history benchmark or the compact policy's `CURRENT` reader.
See [the experiment workflow](current_only_experiment.md) for submission and
interpretation.

## Prepared geometry and token counts

The revised preparation writes `prepared_balanced_v2/`, preserving the previous
`prepared/` files. It backprojects the two RGB-D views, applies the calibrated
workspace crop and 5 mm voxel sampling, and retains up to **2,048 points per
frame**. A nominal 75% quota prioritizes points above world `z = 0.005 m`, balanced
over 10 cm XY cells; the remaining quota covers the broader scene. This is a
geometric height distinction, not an object or table segmentation mask.

Each frame receives **up to 32 observed-point centers**: a nominal 24 elevated plus
eight broad-scene anchors. Deterministic stratified FPS initializes spatially
balanced centroid refinement. Occupied 10 cm XYZ cells receive equal total
weight; updated centers snap to observed member points. The elevated stage runs
first, then its centers remain fixed during the broad-scene stage. Each stage
has a maximum of 20 iterations. This geometry uses no learned weights or
simulator object labels.

Preparation stores the frame-local indices in `center_indices/32`. Both current
and historical paths reuse those indices; CPU loader workers pack them with the
points. Live observations use the same shared selector once per acquired frame.
The teacher still computes learned point/edge features and Gaussian pooling on
every training pass. Clustering assignments do not become pooling edges: those
edges follow the encoder's fixed radius, temporal bound, and nearest-neighbor cap.

| Quantity | Core shape or limit |
|---|---:|
| Point input per frame | `[2048, 6]` XYZRGB plus validity mask |
| Current visual tokens | 32 |
| Historical visual tokens per eight-frame block | 256 |
| Historical robot-event tokens per full block | 8 |
| Total fine leaves per full block | 264 |
| Valid teacher context | At most `33 × (Hc + He) + 35` tokens |

The current observation stays outside history. Conditioning and execution use
separate blocks, and an incomplete execution block contains only its observed
prefix. TREE and FLAT subsequently consume the exact same frozen fine leaves;
the revised geometry does not relax causal alignment or leaf coverage.

## Keeping it current

Layer labels and layout are maintained in
[`scripts/generate_teacher_diagram.py`](../scripts/generate_teacher_diagram.py).
The generator reads the core configuration, instantiates the model on CPU to
count its parameters, and fingerprints the implementation files. It does not
read the dataset, allocate a GPU, run training, or call an external service.

After reviewing the generator against an architecture change, run from the
repository root:

```bash
uv run python scripts/generate_teacher_diagram.py
uv run python scripts/generate_teacher_diagram.py --check
```

Commit the generator and regenerated `.drawio`, `.html`, and `.json` together.
The JSON is an auditable configuration/count/source-hash snapshot. `--check`
detects stale artifacts and validates XML IDs, references, page links and bounds;
it cannot prove the prose matches a newly changed algorithm. Inspect all six
pages after editing their layout. Native draw.io shapes remain editable, but
manual diagram edits must be reflected in the generator before regeneration.

## Verification

On 2026-10-20, the official draw.io MCP server v1.10.0 enumerated all four pages
and opened the native XML. Chromium rendered the four pages without browser
errors or text overflowing its shapes. The HTML checks exercised page selection,
internal page links, zoom, fit, dragging, source tooltips, the Reading notes layer,
the larger lightbox, and opening all four pages in the draw.io editor. CPU
generation, the artifact freshness/structure check,
and Ruff checks passed. This validates the diagram and viewer, not training
throughput or learned model quality.

An earlier update set the core teacher to 100k steps, effective batch 128, microbatch
cap 64 and encoder block batch 128, all three artifacts were regenerated.
The revised **Context & size** page was opened in Chromium and its batching
labels inspected; the text fits its shapes and the browser reported no errors.

On 2026-10-21, the geometry update regenerated all three artifacts with 2,048
points, 32 prepared centers per frame, 256 historical visual tokens per full
block, and the current effective batch of 256. Chromium rendered all four pages;
the updated encoder and context layouts, page navigation, internal links, zoom,
fit, dragging, source tooltips, and layer dialog were checked. The browser
reported no errors, and text bounds fit their shapes on every page. The artifact
freshness/structure check and Ruff check passed. The model still has 6,098,698
trainable parameters: the added geometry is deterministic and adds tokens, not
learned parameters. These checks do not measure training memory or throughput.

On 2026-10-26, the optional previous-joint-command ablation was added to the
historical event and current auxiliary descriptions. All three artifacts were
regenerated; the core default remains enabled and the parameter count remains
6,098,698. Chromium rendered all four pages without browser errors or overflowing
text bounds. The changed encoder and context layouts were visually inspected.
The artifact freshness/structure check and Ruff check passed. This verifies the
documentation layout, not the effect of the ablation on policy quality.

On 2026-10-28, the optional 32-action teacher received a separately labeled note
on the **Action decoder** page and a configuration/count record in the JSON
snapshot. All three artifacts were regenerated while retaining the core
16-action diagram. The snapshot/XML check and Ruff passed. Chromium rendered
the changed decoder page; its text bounds fit every shape and the full page was
visually inspected. This verifies the diagram, not B200 memory or throughput.

Later on 2026-10-28, a separate attention-telemetry note was added below the H32
experiment. All three artifacts were regenerated, with no architecture or
parameter-count change. The snapshot/XML and Ruff checks passed. Chromium
opened the actual HTML and rendered the decoder page; the added note and all
other text fit their shapes, and the full page was visually inspected. Local
layout evidence is retained in `runs/architecture_diagram/attention/`.

The frozen-vision update on 2026-10-28 adds a fifth linked page for the required
FV-Prop/FV-NoProp pair and separate configuration/count entries in the JSON.
The original core pages retain their XYZRGB scope. Chromium opened the actual
HTML, navigated all five pages and found no overflowing text bounds; the new
page and updated navigation were visually inspected. Ruff and the snapshot/XML
check passed. Local layout evidence is in
`runs/architecture_diagram/frozen_vision/`. This checks the diagram, not the
experiment's learned behavior or cluster performance.

On 2026-10-29, the frozen-vision page gained a separately labeled 10 Hz section
and two additional configuration snapshots. The baseline 20 Hz recipe remains
explicit. Chromium rendered all five pages without overflowing text bounds,
and the changed page was visually reviewed. Ruff and the snapshot/XML check
passed. Local layout evidence is in `runs/architecture_diagram/temporal_10hz/`;
this does not measure the new training recipe's performance.

Later on 2026-10-29, the frozen-vision page gained a separate training I/O
section for bounded descriptor prefetch, pinned host buffers, asynchronous
transfers and optional verified staging. Model shapes and parameter counts
remain unchanged; runtime controls are recorded separately in the JSON snapshot.
Chromium opened the final HTML, navigated all five pages and found no overflowing
text bounds; the new section was visually inspected. The snapshot/XML check,
Ruff and diff whitespace check passed. Layout evidence is in
`runs/architecture_diagram/feature_io/`. This verifies documentation consistency,
not HPC storage bandwidth or a training-speed improvement.

The current-only update on 2026-10-29 adds a sixth linked page and a separate
configuration/parameter snapshot, preserving the full-history pages. The new
page explicitly shows a single current observation, spatial-only metadata,
one goal token and the unchanged flow decoder. Chromium opened the actual HTML,
navigated all six pages and found no overflowing text bounds. The current-only
layout and the narrower navigation tabs were visually inspected; an initial
connector crossing a card was rerouted before the final check. Ruff,
the snapshot/XML check and whitespace checks passed. Local layout evidence is
in `runs/architecture_diagram/current_only/`. These checks do not establish
H200 memory fit or learned policy performance.

On 2026-10-31, the decoder page gained a separate validation execution-override
note. It distinguishes eight predicted targets from eight simulator steps,
preserves checkpoint/training defaults and shapes, and records the override in
the JSON snapshot. All three artifacts were regenerated against the finalized
evaluation code. Chromium opened the HTML and navigated all six pages without
overflowing text bounds; the changed decoder page was visually inspected.
Ruff and the snapshot/XML check passed. Layout evidence is in
`runs/architecture_diagram/execute_override/`. This validates documentation
consistency, not the effect of a longer execution interval on policy success.

On 2026-11-03, the frozen-vision page gained a separate Stage P section for
worker-side cached-evidence loading and context selection. It distinguishes the
learned encoder cache from raw CLIP sidecars, shows bounded selected tensors at
the worker/GPU boundary, and preserves the full-history teacher versus compact
reader distinction. The three artifacts were regenerated; Chromium opened the
actual HTML and the added section was visually inspected. Layout evidence is in
`runs/cache_checks/compact_worker_diagram/compact_pipeline.png`. Snapshot/XML and
Ruff checks passed. These layout checks do not establish HPC throughput.

Later on 2026-11-03, the Stage P section was updated for the parent sidecar,
indexed TREE/UNIFORM traversal, tree-free FLAT residual computation and CURRENT
history-read skipping. It shows 64 CPU cores and 16 workers per GPU while keeping
the shared decoder and all causal boundaries unchanged. All three artifacts
were regenerated, and Chromium opened the HTML for a visual review of the
updated section. Layout evidence is
`runs/hierarchy_cache_diagnostic_20261103/diagram.png`.

The **Frozen vision** page now also shows the subsequent router architecture
screen: unchanged dot baseline, nonlinear interaction scoring, TREE child-aware
candidate keys, task-conditioned attention over individual current tokens, and
the combined variant. This section is explicitly separate from teacher and
compact-policy training. Query attention does not read historical tokens; query
slots guide selection rather than becoming extra action-head context. The JSON
snapshot records variant parameter counts and fixed-label experimental settings.
On 2026-11-05 all three artifacts were regenerated; the snapshot/XML check passed.
Chromium opened all six pages without text overflow and the added router section
was visually reviewed. Layout evidence is in
`runs/architecture_diagram/router_architectures/`. This is a documentation check,
not a measured architecture improvement.

On the Frozen vision page, the compact loader now shows the optional shared
memory-mapped history columns. The teacher encodes the same leaves. Decision
roots, incomplete prefixes, token metadata, FLAT residuals and decoder inputs
follow the same causal rules with either storage layout.
