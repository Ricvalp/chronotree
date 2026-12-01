# Chronotree: research status and RSS 2027 writing handoff

**Evidence reviewed through 24 November 2026. Intended audience: ChatGPT helping the researcher prepare the RSS 2027 main-track extended abstract.**

This is a research handoff, not a submission draft. It contains internal paths, identifiable experiment links, negative findings and unfinished work. Those details must be adapted for an anonymous manuscript. The numerical results below distinguish saved local artifacts, verified HPC/W&B records, user-reported results and experiments whose implementation exists but whose outcomes are not available.

The repository is `/home/rvalperga/chronotree`. The inspected committed revision is `378d7fa023773671d11daa1abd8c548b9c288ec0`; additional preference-training and analysis changes are present in the working tree. Individual experiments have their own frozen source and checkpoint identities. This report does not imply they all used the current source. It supersedes the research-status summary in [PROJECT_HANDOFF_FOR_CHATGPT.md](PROJECT_HANDOFF_FOR_CHATGPT.md), dated 10 November, while retaining that document as historical evidence.

## 1. What is established, and what remains open

Chronotree investigates **how a manipulation policy should allocate a limited active history-token budget across spatial and temporal resolutions of previously observed evidence**. A full-history flow-matching policy provides learned visual encodings and initialization. A compact action policy consumes summaries and selected detail from the same archive. TREE and FLAT readers provide matched ways to allocate that detail.

The project has a working real-data and simulation pipeline, a useful full-history teacher, functioning compact policies, learned routers, and substantial diagnostic infrastructure. The current scientific picture is:

1. **The architecture can perform meaningful manipulation using visual history.** The accepted 140k teacher achieved **25/64 = 39.06%** validation success. Some controlled historical-observation interventions strongly affect behavior and success. This establishes useful history dependence on tested cases, not reliable semantic memory on every task.
2. **A bounded-context compact policy works, with lower observed success than the teacher under the reported protocols.** An older compact policy reached **17/64 = 26.56%** with UNIFORM memory and all 16 targets executed. The newer three students achieved approximately **12–14%** in their latest 160-episode random-TREE evaluations. These are different protocols and training lineages; they must not be merged into one learning curve or treated as an isolated measurement of compression cost.
3. **Refinement labels contain reproducible information.** Many first refinements have tiny effects, but a minority matter considerably. Completed allocations can change generated action chunks, and independent-noise measurements confirm useful differences between candidates within the same decision context.
4. **Learned routers sometimes improve offline action-prediction loss.** In complete-route evaluation, both learned TREE selectors improve expert flow-matching loss relative to random TREE on the tested development states.
5. **Those improvements have not translated into a closed-loop success advantage.** In the larger matched 160-episode screen, learned readers achieve 13.13–16.25%, compared with 16.25–18.75% for random readers and 17.50% for UNIFORM. Packet-credit learning has not demonstrated superiority over immediate-credit learning after fitting.
6. **The next implemented experiment changes the learning objective, not the policy or dataset.** It compares within-context pairwise preference training against fresh, exposure-matched gain regression. Its implementation and label audit are complete; real fitting and rollout outcomes are not available in the audited materials.

The strongest present narrative is therefore: **a functioning memory architecture and controlled evidence of useful allocation effects, followed by a scientifically important gap between offline refinement utility and closed-loop benefit.** More experiments could close that gap or explain it. Improvement is a hypothesis, not a promised result.

### Terminology correction: “distilled student”

The compact students inherit the teacher's weights and frozen encodings, but their action objective is **expert-demonstration flow matching**, not matching teacher-generated actions or teacher logits. The precise description is **teacher-initialized compact policies trained with expert actions and frozen teacher encoders**. “Distillation” is acceptable only if its broader transfer/compression meaning is explicitly explained. Earlier router labels based on teacher agreement are a separate procedure.

## 2. RSS 2027 main-track requirements and implications

Checked against the official pages on 24 November 2026:

- Stage 1 is due **4 December 2026, 23:59 AoE**. It is a semi-complete technical paper: hypotheses, problem and methodology must be developed; experiments may be preliminary or missing.
- The limit is **five content pages plus one reference page**, using the official template. No supplementary material is accepted at Stage 1. The submission must be anonymous; external material cannot carry essential evidence.
- After review and rebuttal, invited papers receive an **Extension Charter** specifying further work. The final-paper deadline is **16 April 2027**, with eight pages excluding references. LLM assistance is permitted, but authors remain responsible for correctness, citations and reproducibility. [Official call for papers](https://roboticsconference.org/information/cfp/)

The author FAQ emphasizes that this is a technical research submission, not a position paper. Low performance alone is not a valuable negative result: the work must distinguish explanations through rigorous experiments. Preliminary results should establish feasibility and motivate the hypothesis. [Official author FAQ](https://roboticsconference.org/information/author-faq/)

Reviewers explicitly assess the **value of the hypothesis** and **feasibility of reaching a conclusion**, including falsification. A negative result can be valuable when the methodology produces a meaningful explanation. [Official reviewer guidelines](https://roboticsconference.org/information/reviewer-guidelines/)

**Implication for this project:** we can submit an honest account of the working system, preliminary memory-allocation evidence and unresolved control gap. The submission needs a precise hypothesis, a technically complete method and a credible experiment plan that would distinguish competing explanations. The router's eventual outcome can remain open. This report is substantially longer than the submission should be.

## 3. Research question and fair comparison

The original scientific contract is [PROMPT_CHRONOTREE.md](PROMPT_CHRONOTREE.md). It separates three claims:

| Claim | Present evidence |
|---|---|
| Local space-time tokens provide useful historical evidence | Working policies and bounded causal-intervention diagnostics support this on some tasks |
| Query-conditioned allocation improves a fixed active context | Some offline prediction-loss evidence; no demonstrated closed-loop advantage in the current larger screen |
| Hierarchical allocation offers a better quality/cost tradeoff than strong flat retrieval | Open; neither a success advantage nor a complete end-to-end efficiency comparison is established |

The intended comparison shares the encoded leaves, current observation, goal, compact policy, metadata adapter, action normalization, solver, execution horizon, historical budget and evaluation scenes. **FLAT retains summaries of unselected evidence.** It is not a deliberately weak baseline that discards everything outside its chosen leaves.

The full-history teacher uses action-query cross-attention over history, not dense history-to-history self-attention. Its read cost is already linear in history size for fixed action-query count. Chronotree must be compared against that actual implementation, not an artificially quadratic teacher.

The central budget is **128 historical tokens**. Current-scene, goal and clock tokens are additional. The archive grows with episode length: **bounded active context does not mean bounded total memory**. Encoding, archive updates, topology scans, candidate construction, scoring, CPU/GPU transfers and action decoding all belong in an eventual efficiency result.

## 4. Benchmark, data and causal protocol

The benchmark is **RoboMME**, with 100 released training demonstrations for each of 16 tasks: **1,600 demonstrations**. Official validation and test are separate seeded environment configurations, 50 per task. These are not assumed to have released expert action files.

| Suite | Tasks |
|---|---|
| Counting | BinFill, PickXtimes, SwingXtimes, StopCube |
| Permanence | VideoUnmask, VideoUnmaskSwap, ButtonUnmask, ButtonUnmaskSwap |
| Reference | PickHighlight, VideoRepick, VideoPlaceButton, VideoPlaceOrder |
| Imitation | MoveCube, InsertPeg, PatternLock, RouteStick |

The benchmark revision is pinned to `6503b26e00ff338611fceb039417fbc64826ccc8`, with the corresponding ManiSkill fork pinned in the repository. Training and evaluation preserve the continuous joint-action interface.

Important correctness properties:

- Real replay established `post_action_v1`: recorded observation `o_j` follows recorded command `a_j`, so the next target begins at `a_(j+1)`. Reset's automatic initial execution step is accounted for.
- The current observation is included once. Execution history contains strictly earlier observations. Any supplied initial conditioning video is retained in a separate bank.
- At reset, execution history is empty. We do not fabricate repeated frames to fill a window.
- Incomplete history blocks use only their observed prefix. Cached completed-block encodings cannot be substituted when they contain future frames.
- No hidden object IDs, simulator object poses, oracle subgoals, expert future actions, task-success flags or episode IDs enter policy/router features.
- Invalid action slots and unavailable dimensions are masked. Stick tasks' unavailable gripper coordinates are handled separately from terminal padding.

Sources: [data contract](docs/data_contract.md), [reset distribution audit](docs/reset_distribution_audit.md).

Most results here use **official validation**, not official test. A 64-episode run means four configurations per task; 160 means ten per task. With equal completed denominators per task, macro success equals total successes divided by total episodes. Infrastructure errors, missing episodes and ordinary policy failures must remain distinct.

The latest study also has episode-disjoint offline development and reserved partitions inside the released demonstrations. These are different from official simulator validation/test. New student/router training excludes the diagnostic episodes and reserved router partition, but the full-history teacher may already have seen those demonstrations. Offline results are not evidence of an entirely unseen end-to-end system.

## 5. The actual model used by the accepted teacher

The accepted model is the **frozen-vision, no-proprioception, 10 Hz** variant. Old core configuration defaults and earlier four-center experiments do not describe it.

| Stage | Implementation |
|---|---|
| RGB-D input | Front and wrist cameras are backprojected and fused into world coordinates; up to 2,048 selected XYZRGB points per retained frame |
| Frozen visual features | Pretrained OpenAI CLIP RN50 three-convolution stem and first residual stage, independently per camera; 256-channel 64×64 maps from 256×256 images |
| Point descriptors | Features sampled at each point's original camera pixel; learned LayerNorm and 256→128 projection, concatenated with XYZRGB: 134 values |
| Point embedding | MLP 134→256→256 with SiLU |
| Local space-time encoding | 32 observed-point centers/frame; relative XYZ/time edges, MLP 260→256→256 and Gaussian weighted pooling, at most 128 neighbors per center |
| Historical blocks | Eight retained frames per local block, hence 256 visual leaves for a complete block; causal prefixes for incomplete blocks |
| Current scene | One latest frame encoded separately into 32 visual tokens |
| Goal | Learned byte-level text Transformer: width 256, two layers, eight heads; one pooled goal token; not CLIP's text encoder |
| Metadata/read adapter | Content projection plus a 23-field spatial/temporal/source/count metadata MLP, followed by normalization |
| Clock | One token from conditioning/execution clocks |
| Flow decoder | 16 noisy action queries, width 256; four blocks of eight-head query self-attention, context cross-attention and 256→1024→256 feed-forward layers; output eight-dimensional flow velocities |

Spatially balanced clustering places centers; geometric sampling emphasizes above-table points with a 75% foreground quota. It does not use object masks or semantic membership labels. The visual encoder has one local edge/pooling stage; it is not a deep global graph Transformer.

**No explicit measured proprioception, previous joint commands or previous gripper commands enter this variant.** Robot pixels, calibrated geometry, spatial metadata and clocks remain visible. “No proprioception” does not mean the model has no visual evidence about robot pose or no temporal information.

The teacher context contains `N_history + 32 current + 1 goal + 1 clock` valid tokens. At compact budget 128, the corresponding maximum is **162**. Padding is masked and does not count as evidence.

The active teacher policy has **5,888,650 trainable parameters**: visual encoder 266,370; goal encoder 1,186,304; metadata adapter 138,240; clock 768; action decoder 4,296,968. Serialized weights include disabled state/event modules, totaling 6,164,874 parameters. The external frozen CLIP feature extractor has another 244,576 parameters. Compact adaptation trains the decoder, adapter and clock: **4,435,976 parameters**.

Architecture references: [interactive diagram and notes](docs/architecture_diagram.md), [machine-readable snapshot](docs/diagrams/teacher_architecture.json), [spacetime encoder](src/stmem/models/spacetime_encoder.py), [action decoder](src/stmem/models/action_flow.py). The counts above refer to `variants.fv_no_prop_10hz`, not the older top-level XYZRGB model.

### Actions and execution

An action is **seven absolute Panda joint-angle targets plus a gripper command**, not a torque or Cartesian displacement. The simulator's joint-position controller tracks them. The decoder predicts flow velocities; integrating them produces normalized action targets, which are then denormalized. Inference starts from Gaussian action noise and uses **eight Euler integration steps**.

The accepted protocol predicts **16 targets at 10 Hz**, a 1.6-second horizon. Each target is held for two native 20 Hz control steps; there is no interpolation between targets. Executing eight targets means replanning every 0.8 seconds. Executing ten or sixteen changes the controller and must be reported explicitly. The accepted evaluation overrides the checkpoint configuration's shorter default execution horizon.

## 6. What TREE, FLAT, UNIFORM and the router mean

Each archived fine token is a learned local visual feature with geometry, time and source metadata. Parent summaries are deterministic: descendant-content sum, count, mean, spatial support, temporal interval and topology are combined recursively. There is no separately trained coarse encoder. Summaries are formed before nonlinear read adaptation. Historical attention adds a `log(count)` bias; a leaf has mass one. This does not make summary attention exactly equivalent to attending over all descendant leaves.

| Term | Meaning |
|---|---|
| FULL | Teacher reads every available causal fine historical leaf |
| TREE | A frontier of coarse/fine nodes partitions the historical leaves exactly once; refining a node replaces it with children |
| FLAT | Selected fine leaves plus residual summaries of the unselected leaves, separated by nonempty source/modality groups; residuals count toward the budget |
| UNIFORM | A deterministic balanced allocation baseline independent of a learned query-conditioned gain score |
| CURRENT | No historical context; current visual/goal inputs remain according to the experiment |
| Random TREE/FLAT | Same feasible allocation machinery and coverage rules, with random choices rather than learned scores |
| Immediate credit | Train the scorer on the loss effect of the first refinement in a candidate allocation |
| Packet credit | Train it on the effect after completing a coherent sequence of refinements, normally adding up to eight history tokens |

In the current immediate-versus-packet pilot, **both learned controllers execute whole packets**. Only the credit used to train their scorers differs. “Final denoised actions” is a separate, older label objective; it is not synonymous with “packet.”

TREE and FLAT preserve exact coverage of encoded leaves, not lossless raw observations. Local point neighborhoods can overlap. The tree uses spatial hierarchy inside blocks and a temporal forest across completed blocks; partially observed blocks retain separate causal representations.

The current utility router is a **300,185-parameter two-tower interaction MLP**, distinct from the older attention-based router experiments:

- Its **1,030-dimensional query** concatenates the current visual-token mean, task embedding, selected-record mean and maximum (256 values each), plus two clocks and four budget/cost scalars. The selected-record mean is unweighted and includes residual summaries; it is not a fresh scan of all fine leaves.
- Its **537-dimensional candidate vector** contains region mean/maximum features, two costs and 23 metadata values, with decision-dependent age slots zeroed.
- Query and candidate towers map 1030→128→128 and 537→128→128 using Linear–SiLU–Linear–LayerNorm. An interaction head consumes `[q, k, q*k, abs(q-k)]`, maps 512→128→1 and adds a metadata-dependent bias.

It outputs a scalar score per feasible allocation and refreshes its query after each selected packet. Expert actions, flow noise/time and teacher outputs are labels/diagnostics only, never router inputs. There is **no cross-attention over current or historical tokens inside this scorer**; pooling can discard useful spatial information. The prototype still incurs topology/proposal costs and cannot inherit a blanket O(B) runtime claim from the original fixed-query heap design. Sources: [utility routing](src/stmem/memory/utility_routing.py), [scorer implementation](src/stmem/models/router.py).

## 7. Development history: why the current configuration exists

| Phase | What was tried | What we learned |
|---|---|---|
| Initial XYZRGB policies | Joint-angle flow policies with history, state and prior-command inputs | Movement templates could look plausible while missing the cube; declining training loss was insufficient |
| Geometry and grounding | More above-table points, spatially balanced centers, 32 history centers/frame; inspect translated cubes and first chunks | Better visual retention was motivated and implemented; no clean isolated benchmark ablation attributes all later gains to sampling alone |
| Command/proprioception ablations | Remove previous joint commands; later frozen CLIP features with explicit state removed | Removing command history alone did not solve grounding; current accepted model uses frozen visual features and no explicit state/commands |
| Action horizons | H32 at native cadence; H16 with observations/actions at 10 Hz; execution-horizon sweeps | Longer physical prediction/execution horizons can affect button completion; solver steps and executed targets are distinct settings |
| Current-only control | Separate model with current vision/task, no history or clock | Local grasping successes show current-only control is possible; a fully matched benchmark comparison remains needed |
| Compact adaptation | Shared decoder trained with random TREE/FLAT and control contexts | Compact manipulation works; observed success remains lower than the teacher's under the reported protocols, with persistent timeouts |
| Original routers | Teacher-agreement labels, velocity and final-action objectives; longer fits and architecture variants | Approximately chance held-out ordering despite training fit; more optimizer updates alone did not resolve the issue |
| Utility addendum | Matched student samplers, expert-loss labels, immediate versus completed allocation, independent-noise checks | Reproducible allocation effects exist; some transfer into generated chunks and offline learned routes |
| Larger router rollouts | Seven controllers at identical student/scene/budget/control settings | No learned-router success advantage; stronger objective/behavior tests are warranted |

These changes were developed iteratively, not as a single factorial experiment. A paper should not present the entire development sequence as controlled evidence for each component.

## 8. Teacher and compact-policy success ledger

These results were checked against local provenance and authenticated W&B configuration/summary records on 24 November. No new simulations were run to write this report.

### 8.1 Full-history teacher

All rows use FULL, H16 at 10 Hz, execute-eight and eight flow steps, official validation, zero infrastructure errors.

| Teacher updates | Episodes | Successes | Success | Timeouts | Evidence |
|---:|---:|---:|---:|---:|---|
| 104,110 | 64 | 20 | 31.25% | 6 | [verified repeat](https://wandb.ai/ricvalp/chronotree/runs/97fb61b794b38aa8) |
| **140,000, accepted** | **64** | **25** | **39.0625%** | **6** | [accepted evaluation](https://wandb.ai/ricvalp/chronotree/runs/a9e2ab943ccc6d04) |
| 160,000 | 64 | 20 | 31.25% | 13 | [evaluation](https://wandb.ai/ricvalp/chronotree/runs/80ce5cf543687430) |
| 180,000 | 64 | 22 | 34.375% | 10 | [evaluation](https://wandb.ai/ricvalp/chronotree/runs/c5720c3fb79ff8c4) |
| 180,000, expanded | 160 | 51 | 31.875% | 20 | [expanded evaluation](https://wandb.ai/ricvalp/chronotree/runs/7de747e1c270089b) |
| Later snapshot evaluated 13 Nov; training step not recorded in retrieved metadata | 160 | 49 | 30.625% | 20 | [latest retrieved evaluation](https://wandb.ai/ricvalp/chronotree/runs/a3c5adeadd445d4c) |

The 140k checkpoint is the **best observed teacher on the 64-episode selection protocol**, not a statistically established global optimum. Its 39.06% must not be directly compared with a 160-episode score as if the scene sets were identical. Continued training did not produce monotonic validation improvement. An evaluation run's W&B logging step is not its checkpoint's training step.

### 8.2 Older compact lineage, from the 104,110-step teacher

All listed rows use B128 and 64 validation episodes. “TREE/FLAT” here means random selection, not a learned router.

| Compact updates | Reader | Executed targets | Successes | Success |
|---:|---|---:|---:|---:|
| 80k | TREE | 8 | 8/64 | 12.50% |
| 80k | FLAT | 8 | 11/64 | 17.1875% |
| 80k | UNIFORM | 8 | 7/64 | 10.9375% |
| 90k | TREE | 10 | 12/64 | 18.75% |
| 90k | FLAT | 10 | 15/64 | 23.4375% |
| 90k | UNIFORM | 10 | 12/64 | 18.75% |
| 90k | TREE | 16 | 11/64 | 17.1875% |
| 90k | FLAT | 16 | 15/64 | 23.4375% |
| 90k | **UNIFORM** | **16** | **17/64** | **26.5625%** |

The earlier commonly cited 23.44% is therefore not the best observed compact result across all protocols. The 80k→90k and execute-eight→ten changes are confounded if compared together. At 90k, extending execution to sixteen does not help every reader. Sources include [FLAT/10](https://wandb.ai/ricvalp/chronotree/runs/c35d5ea653fd0c2c) and [UNIFORM/16](https://wandb.ai/ricvalp/chronotree/runs/6b8b9d314bd841c7). Some directory names contain stale execution settings; immutable manifests take precedence.

### 8.3 New matched student designs, from the 140k teacher

- **S_STD:** baseline compact context mixture: 45% TREE, 45% FLAT, 5% UNIFORM, 5% CURRENT, with variable budgets/intermediate contexts.
- **S_STAGE:** replace part of TREE/FLAT exposure with contexts encountered during sequential random routing, using single refinement moves.
- **S_PACKET:** matched routing-stage/budget exposure, but coherent allocation packets rather than individual moves.

All start from the same teacher with fresh optimizers and frozen visual/text encoders. Expert decisions/noise schedules and permitted episodes are matched. The intended endpoint is 100k updates, effective batch 128, actual microbatch 64 on each of two GPUs, LR 1e-4 with warmup and cosine decay to 1e-5. Recovery checkpoints are frequent; numbered snapshots every 5k support matched development comparisons.

The latest completed baseline evaluations retrieved are:

| Student | Updates | Reader/protocol | Success | Timeouts | Other failures |
|---|---:|---|---:|---:|---:|
| S_STD | 100k | Random TREE, B128, execute-eight | **23/160 = 14.375%** | 47 | 90 |
| S_STAGE | 100k | Same | **19/160 = 11.875%** | 52 | 89 |
| S_PACKET | 96k | Same | **21/160 = 13.125%** | 49 | 90 |

All have zero infrastructure errors. Evidence: [S_STD](https://wandb.ai/ricvalp/chronotree-routers/runs/105ebd827db89ef2), [S_STAGE](https://wandb.ai/ricvalp/chronotree-routers/runs/b3f416ae17919a34), [S_PACKET](https://wandb.ai/ricvalp/chronotree-routers/runs/2e6ca0ea6291178f).

Earlier 16–22% results came from smaller 64-episode checks and unequal earlier checkpoints, not these endpoints. S_PACKET did not complete 100k in the audited records. Consequently, the utility analysis uses **95k snapshots of all three** for equal exposure. It remains a development comparison; the predeclared 100k/reserved-partition study is not complete. New students also have episode exclusions absent from the older lineage, so cross-lineage differences cannot be assigned solely to their context samplers.

## 9. History use and the persistent failure modes

### 9.1 Positive causal evidence, with limited semantic interpretation

For an older 104,110-step teacher, matched natural resets on four validation configurations per task, execute-ten, produced:

| Intervention | SwingXtimes | VideoRepick | VideoPlaceOrder |
|---|---:|---:|---:|
| FULL | 4/4 | 1/4 | 0/4 |
| Remove initial conditioning video | 4/4, no-op | 0/4 | **3/4** |
| Remove execution history | 0/4 | 0/4 | 0/4 |
| Remove all history | 0/4 | 0/4 | 0/4 |

Keeping only roughly two seconds of Swing history also gave 0/4. A count-preserving history permutation gave 0/4. The 120k teacher reproduced the table's aggregate outcomes and the recent-window failure; the permutation control was not repeated as an exactly matched 120k comparison.

This shows history can be necessary for these policies, but the Swing failures occurred during grasp/lift/first-swing continuity, before counting was isolated. The VideoRepick case supports sequence completion more strongly than target identity. VideoPlaceOrder demonstrates that conditioning can also hurt. History erasure/permutation introduces out-of-distribution inputs; it does not establish the best achievable performance of a separately trained current-only policy.

Other diagnostics temper stronger claims:

- On ten ordinary VideoUnmaskSwap configurations, the older teacher succeeded once; eight first grasps targeted the wrong container. It did not always choose one fixed container, but reliable cue-following was not demonstrated. This is not a measured comparison with a random full-task policy.
- In one reveal-video color-swap counterfactual, recomputed historical features barely redirected the first chunk while the current scene stayed fixed. One case cannot establish universal history blindness.
- Genuine expert-prefix handoffs rescued some older policies. They jointly change state, history and task progress, so they do not isolate a single input shortcut.
- Attention mass/entropy telemetry measures allocation of attention weights, not causal necessity or semantic correctness. Token-count baselines matter when history has far more tokens than current vision.

Sources: [history/repeatability diagnostics](docs/gain_repeatability.md), [120k inspection](docs/teacher_120k_inspection.md), [expert-prefix handoff](docs/expert_prefix_handoff.md).

### 9.2 Button hovering and replanning

Videos repeatedly show policies approaching the final button but failing to commit. At least one saved-state experiment identified a concrete mechanism: the first eight targets contained little descent while targets 9–16 predicted a substantial downward press. Replanning after eight discarded the useful tail and postponed descent again. Executing the saved full chunk completed that case.

This motivates execution-horizon controls and separate losses on the actually executed prefix. It does **not** show that every timeout has this cause, or that the problem is a low-level contact controller. Ordinary failures remain more numerous than timeouts in the latest student aggregates. A previously identified terminal/unavailable-action-input mismatch was deliberately deferred; the utility experiments preserve the existing convention and do not silently fix it mid-comparison. These utility panels exclude states without a complete H16 horizon for available action dimensions, which may underrepresent the terminal button phase; structurally unavailable gripper dimensions remain separately masked.

Source: [button-hover diagnostic](docs/button_hover_diagnostic.md). Any repair or phase-targeted objective should be a separate matched experiment.

## 10. Router experiments before the utility addendum

The first router datasets rewarded agreement with a full-history teacher. For a candidate refinement, utility was the reduction in teacher–compact discrepancy, normalized by additional tokens when appropriate.

- **Velocity labels:** teacher and compact policy receive the same expert/noise interpolated action and flow time; compare their velocity predictions.
- **Final-action labels:** teacher and compact policy start from identical pure Gaussian chunks, integrate eight flow steps and compare final normalized actions. Expert actions do not initialize this generation.

Both label types score one immediate memory refinement. Completing action-flow integration is distinct from completing a multi-refinement memory packet.

Initial datasets had 16k decision-context IDs per reader/objective, up to four candidates each; one refresh added 8k contexts. These counts are contexts, not independent robot demonstrations. Router fitting/validation episodes were disjoint, although the underlying policies could already have seen both.

Completed 10k-with-refresh runs gave held-out pair-order accuracy of **51.23% TREE/velocity, 51.72% FLAT/velocity, 50.05% TREE/final-action and 51.24% FLAT/final-action**. A 100k TREE/velocity fit reached 60.54% training ordering but 50.88% held-out ordering; held-out regression was worse than its zero-prediction baseline. Longer final-action fits and architecture variants also failed to produce a convincing generalization improvement.

Architecture tests included dot products, MLP scoring, child features, attention over current tokens and combinations. The often-mentioned approximately 52% result is **label ranking**, not task success. A documented 52.33% peak was not retained; the retained checkpoint had 51.98%. Do not claim the exact peak model was evaluated.

These results motivated changing the scientific question: perhaps an immediate teacher-agreement target is a weak description of useful memory, or the compact policy has not learned to exploit detail. They did not prove the router simply needs more steps or a larger dataset.

## 11. What the utility addendum changed

[chronotree_router_utility_addendum.md](chronotree_router_utility_addendum.md) asks whether labels are informative **conditional on how the student was trained and how contexts are constructed**. It introduces matched student samplers, coarse/rich backgrounds, equal-cost refinement packets, expert-action loss, independent confirmation draws, capability controls and generated-action checks.

For normalized expert actions `a`, Gaussian noise `epsilon`, flow time `u`, context `F` and validity mask `M`:

```text
x_u = (1-u) * epsilon + u * a
target_velocity = a - epsilon
L_expert(F) = masked_MSE(v_student(x_u, u, F), target_velocity, M)
gain(F -> F') = L_expert(F) - L_expert(F')
```

Positive gain means lower supervised loss. It does not mean a measured increase in success probability. Full-H16 loss is the primary target; first-eight-target loss is a secondary control under the accepted execute-eight protocol. Teacher agreement is retained separately, rather than combined into an arbitrary weighted objective.

Four discovery and four independent confirmation noise/time draws are used. Each draw is shared across candidates/readers/students for the same state. Candidates are fixed before losses are measured. Discovery can select candidates; confirmation estimates the effect of that selection without reselecting winners.

**Two distinct meanings of “confirmation” must remain separate:** independent noise draws within a development state are already used; the reserved episode partition for the original final study is not thereby consumed or completed.

### 11.1 Three-student utility measurements

The completed development study measured the same **128 decisions** for S_STD, S_STAGE and S_PACKET at **95k updates**. It compared TREE/FLAT, B64/B128, first moves/completed packets, controls and capability references. The full declared panel has 256 decisions; its other half is reserved.

At B128, loss-informed completed-packet selection reduces mean expert-FM loss relative to random packets by approximately:

| Student | TREE | FLAT |
|---|---:|---:|
| S_STD | 3.20% | 5.17% |
| S_STAGE | 3.18% | 5.49% |
| S_PACKET | 3.54% | 4.19% |

The reported packet-versus-first-move comparisons consistently favor completed-packet credit in this diagnostic selection setting. However, S_STD has better absolute loss than S_STAGE at B128; a larger relative gain from a worse starting loss is not a better policy. Student packet training is not established as beneficial.

The original [measurement report](docs/report.md) correctly marks H1–H8 **inconclusive at the primary-study level** because the common 100k endpoint/reserved matrix is unfinished and some optional tests were not activated. Later development results are useful evidence, not permission to overwrite that status.

For the writing discussion, their present scope is:

| Addendum hypothesis | Development evidence and remaining gap |
|---|---|
| H1: immediate utility is sparse | Gain distributions support many small first-move effects and a concentrated tail; they do not establish a universal sparsity law |
| H2: richer background suppresses the same refinement's utility | Paired-background measurements exist; no general conclusion should be inferred merely from different budgets or different candidates |
| H3: refinement has delayed value | Completed-packet diagnostic selection is promising; trained packet scorers have not established superior control |
| H4: detail is complementary | The optional controlled interaction panel was not activated in the reported primary study |
| H5: the decoder cannot use useful detail | Generated chunks can change; reliable task-correct semantic choices still require behavioral evidence |
| H6: teacher agreement is misaligned with expert utility | Earlier diagnostics found conflicting preferences; the newer pilot directly uses expert loss, which is still a control surrogate |
| H7: student context training changes useful refinement | Matched 95k measurements exist, but S_STAGE/S_PACKET have not established a policy improvement over S_STD |
| H8: student and router specialize to each other | Crossed student/router evaluation or a controlled adaptation cycle remains outstanding |

### 11.2 Generated chunks: completed diagnostic, not simulation

The common selected-case follow-up completed **48/48 cells: 16 development-selected cases × three students**, with two fresh Gaussian draws and eight integration steps. For S_STD, packet-selected versus immediate-selected contexts changed expert action MSE as follows:

| Case | Immediate-selected | Packet-selected |
|---|---:|---:|
| PickHighlight, episode 18, decision 116 | 0.321409 | 0.0331661 |
| SwingXtimes, episode 76, decision 220 | 0.0381839 | 0.00378362 |
| PatternLock, episode 78, decision 8 | 0.0416126 | 0.0619362 |

There are improvements and counterexamples. These selected cases show that allocation can affect fully generated chunks, not merely a velocity-loss scalar. Predicted FK paths are not realized contact trajectories, and this diagnostic did **not** run simulator continuations or establish task success.

## 12. The current learned-router pilot and its results

The pilot freezes **S_STD at 95k** and trains four scorers: TREE/FLAT × immediate/packet. The architecture and candidate/controller rules are matched. Both credit rules select and execute whole packets.

### 12.1 Dataset and fitting scale

The new pilot planned 4,096 fitting decisions; **4,063 were eligible**, spanning 1,208 training episodes and all 16 tasks. Two reachable contexts per decision produce **8,126 fitting contexts per reader**. There are 64,730 FLAT and 61,676 TREE candidate rows. Development uses 128 decisions from 64 episodes, 256 contexts per reader, with 2,048 FLAT and 1,966 TREE candidates.

Thus this is larger than a tiny memorization test, but not hundreds of thousands of independent episodes or decisions. Repeated contexts/candidates/noise draws are correlated. Candidates are limited to feasible, equal-cost pools of up to eight, and the label distribution does not exhaust every deployment history.

Each scorer receives 5,000 updates with batch 256. The four fits use the same feature specification/capacity. Fitting uses discovery labels; confirmation remains measurement. W&B runs are in **`chronotree-routers`**. See [pilot documentation](docs/utility_router_pilot.md).

### 12.2 Individual refinement selection on development contexts

Mean independently confirmed packet gain of the learned choice minus a uniformly random candidate:

| Router | Gain over random | 95% episode-bootstrap interval |
|---|---:|---|
| TREE immediate | 0.000329 | [−0.000867, 0.001597] |
| TREE packet | 0.000859 | [−0.000208, 0.001973] |
| FLAT immediate | 0.002947 | [0.000990, 0.005278] |
| FLAT packet | 0.002496 | [0.000670, 0.004659] |

These values come from the researcher's pasted HPC summaries under `runs/utility_router_std95k/fits/*/evaluation/summary.json`. They are raw expert-FM loss units, not percentages or success rates. Intervals resample episodes within tasks and do not measure training-seed robustness.

### 12.3 Complete router-built contexts on expert states

The next diagnostic completed **128/128 development states**. Routers build the entire B128 context sequentially, refreshing their inputs after each allocation, before fresh expert/noise loss evaluation. This tests the assembled route rather than one isolated choice.

| Learned selector versus matching random reader | Full-H16 loss improvement, 95% interval | Executed-prefix improvement, 95% interval |
|---|---|---|
| TREE immediate | 0.005737 [0.002004, 0.009632] | 0.004540 [0.002053, 0.007651] |
| TREE packet | 0.006166 [0.001284, 0.010677] | 0.005257 [0.001578, 0.008997] |
| FLAT immediate | 0.006288 [−0.001373, 0.015672] | 0.006077 [0.002093, 0.010529] |
| FLAT packet | 0.005257 [−0.003070, 0.014463] | 0.003542 [−0.001743, 0.008689] |

Both learned TREE methods also improve these offline losses against UNIFORM. Packet-versus-immediate intervals include zero for both readers. This is stronger evidence than isolated refinement scoring, but it remains evaluation on expert demonstration states rather than policy-induced rollout states.

### 12.4 Matched closed-loop comparison: no demonstrated advantage

The expanded screen fixes S_STD95k, B128, H16, execute-eight, eight flow steps, evaluation seed 1701 and the same **160 official validation configurations** for all readers.

| Selector | Successes | Success | Timeouts | Evidence status |
|---|---:|---:|---:|---|
| TREE immediate | 24/160 | 15.00% | 53 | Complete local copy, zero errors |
| TREE packet | 21/160 | 13.125% | 55 | Complete local copy, zero errors |
| TREE random | 30/160 | 18.75% | 39 | Complete local copy, zero errors |
| FLAT immediate | 24/160 | 15.00% | 49 | Complete local copy, zero errors |
| FLAT packet | 26/160 | 16.25% | 42 | User-reported completed retry, zero errors |
| FLAT random | 26/160 | 16.25% | 50 | Complete local copy, zero errors |
| UNIFORM | 28/160 | 17.50% | 52 | Complete local copy, zero errors |

The locally copied FLAT-packet folder still contains an earlier failed attempt with zero completed episodes. The later 26/160 summary was supplied by the researcher; its updated per-episode artifacts should be copied before paired statistical analysis. It must not be confused with that failed attempt.

The smaller 32-episode screen had learned-reader successes around 22–25% and UNIFORM 28%; those scene IDs are included in the expanded run. The expanded result is **not an independent replication** of the screen.

**Interpretation:** the learned methods are no better by aggregate count than their matched controls here. This does not prove every learned router is statistically worse, but it rules out describing the present comparison as a demonstrated success advantage. Packet credit has not solved timeouts. TREE superiority over FLAT is not established.

## 13. Effect distributions and the reason for preference training

The gain-distribution report uses the real S_STD95k labels. The near-zero threshold is **1e-4 in raw expert-FM gain units**: a numerical/descriptive tolerance, not a threshold for practical control relevance.

| Fitting labels | Near-zero confirmed gains | Share of total absolute gain magnitude in the top 1% |
|---|---:|---:|
| TREE, first move | 52.45% | 26.47% |
| FLAT, first move | 73.22% | 45.01% |
| TREE, completed packet | 35.73% | 25.06% |
| FLAT, completed packet | 32.36% | 28.25% |

Effects are concentrated: many tiny changes coexist with a smaller number of larger helpful or harmful changes. This is **not a fitted power-law result**. Absolute magnitude includes harmful refinements; summing magnitudes does not estimate the benefit of jointly executing them. A log-y histogram makes tails visible but cannot prove a power law.

A global tail could merely distinguish easy and difficult states without helping choose candidates within any state. The completed CPU-only within-context audit addresses that concern:

| Development packet choices | Discovery-selected minus random, measured on confirmation | Within-context share of candidate variance |
|---|---|---:|
| FLAT, 256 contexts | **0.006183 [0.003987, 0.008846]** | 83.63% |
| TREE, 256 contexts | **0.005800 [0.003775, 0.007971]** | 73.37% |

Only 1.56% of development packet contexts were entirely near-tied under the numerical tolerance. This differs from the fraction of individual near-zero gains: a context can contain many negligible candidates and one useful alternative.

Selection above uses discovery losses, not a learned router, and confirmation is not maximized to define an oracle. The result shows a real choice is available in the label dataset. It does not show that the available router features can predict it or that choosing it improves closed-loop success.

Sources: [gain-distribution guide](docs/utility_gain_distribution.md), [local distribution report](runs/chronotree_gain_distribution/report.md), [local within-context report](runs/chronotree_context_audit/report.md).

## 14. What is implemented next, and what is not yet a result

The next comparison is **TREE/FLAT × fresh gain regression/pairwise preference**, using existing completed-packet full-H16 discovery labels. It does not require new teacher training, student training, data preparation or label generation.

Within each reader:

- Both arms start from identical MLP weights and see the same candidate pairs: sample a context uniformly, then two distinct candidates uniformly within it. Batch 256 means 128 pairs.
- Regression predicts the signed gains with Smooth L1 and fitting-only scaling.
- Preference learns which candidate is better within that context using `softplus(-sign(g_a-g_b) * (s_a-s_b))`.
- Discovery gaps at most 1e-4 produce no preference gradient. Helpful-versus-harmful and harmful-versus-more-harmful pairs remain eligible. An all-tie batch skips the optimizer update; actual update counts are logged.
- Five thousand matched candidate batches define the fixed endpoint. Confirmation and development measurements do not define gradient targets, training pairs or a confirmation-selected best checkpoint.
- Tied, harmful and single-candidate contexts remain in evaluation denominators. No result is obtained by dropping difficult cases after seeing their outcomes.

The fresh regression baseline matters: comparing a new pair-sampled preference fit only with the old candidate-sampled regressor would confound objective and sampling.

After fitting, the same complete-route diagnostic compares all four scorers with random TREE, random FLAT and UNIFORM. Development curves and confirmed selection gains are logged in `chronotree-routers`. The implementation has targeted CPU invariant tests and an actual real-label CPU audit; these validate machinery, not learned-router performance. **No real preference-fit or route outcome is present in the materials reviewed for this report.**

Ready-to-run instructions, resource settings, status commands and output locations are in [docs/utility_router_preferences.md](docs/utility_router_preferences.md). The launchers are `hpc/utility_router_preferences.py` and `hpc/utility_router_routes.py`. Four independent fits request one B200 each; the route diagnostic is separately parallelized. The researcher controls actual HPC submission.

### Discriminating next experiments, in order

1. **Complete the matched preference-versus-regression test.** Primary outcome: independent complete-route expert-loss improvement, with the executed prefix reported separately. This asks whether relative choice is easier to learn than absolute utility. It does not directly test new visual representations.
2. **Connect allocation to the relevant action decision.** On preselected button-transition and hidden-target cases, compare routes, integrated chunks and paired simulator continuations. Include counterexamples and ordinary states. Keep solver/execution settings matched, and record whether a useful action is predicted only in the discarded tail.
3. **If offline improvements persist without rollout gains, distinguish distribution mismatch from objective mismatch.** Measure expert-FM preferences and generated behavior at policy-visited states when valid supervision can be obtained; test controlled rollout-state collection separately from the existing demonstration-only labels. Do not assume an expert oracle exists for arbitrary failed states.
4. **Evaluate promising selectors in a larger paired simulator study.** Use the same student, budget, exact configurations and control settings; compare against both matched random selection and UNIFORM. Analyze paired successes/task strata, not only averages. Avoid another broad sweep selected repeatedly on the same validation scenes.
5. **Finish the final protocol and efficiency evidence.** Resolve the common student endpoint, preserve the reserved partition, freeze checkpoint/reader/control settings, and measure total latency/storage versus history length. Final official-test evaluation and replication across training seeds remain future work.

Simply training longer, increasing the label count, or adding full-history attention to the router is not yet a supported remedy. Longer fits have already failed to solve generalization; the value of substantially more diverse label data remains open. Full-history router attention may undermine the efficiency hypothesis unless used explicitly as a diagnostic.

## 15. How to frame the extended abstract

A defensible central hypothesis is:

> Under a fixed active memory budget, preserving coarse coverage while allocating spatial and temporal detail according to its action relevance can improve history-dependent manipulation; whether that utility is learnable and survives closed-loop deployment depends on the credit target and the compact policy's context exposure.

It should be broken into testable parts rather than presented as one already-proven claim:

| Question | Supporting experiment | Falsifying or limiting outcome |
|---|---|---|
| Is useful refinement utility present? | Paired candidates, independent-noise confirmation, within-context analysis | Choices fail to reproduce or differ only by numerical noise |
| Does delayed/packet credit help? | Same completed allocation, immediate versus packet supervision | Fitted packet scorers do not improve full routes or control |
| Does student exposure matter? | Same initialization/data/compute; S_STD versus S_STAGE/S_PACKET | Changes only worsen the base policy or inflate gains without reducing absolute loss |
| Can a router exploit the signal? | Matched regression/preference and complete-route evaluation | Better fit without held-out selection improvement |
| Does offline utility improve behavior? | Matched generated chunks and paired closed-loop runs | Loss gains fail to change relevant decisions or success |
| Is hierarchy worthwhile? | Strong learned FLAT with residuals, matched B and full cost accounting | No favorable success/latency/storage tradeoff |

The submission can emphasize a technically complete, causal memory framework and a rigorous investigation of allocation credit. The current evidence makes the gap between **available utility**, **learned utility** and **deployed control benefit** particularly important.

Suggested five-page content allocation, as writing advice rather than an RSS requirement:

1. Problem, motivation and explicit hypotheses; avoid making benchmark supremacy the premise.
2. Causal visual archive, deterministic summaries and exact-coverage TREE/FLAT comparison.
3. Shared compact policy, router inputs, immediate/packet objectives and matched student exposure.
4. A small set of preliminary results: working teacher/compact control, confirmed refinement signal, and the honest offline-versus-closed-loop discrepancy.
5. Discriminating experiments, efficiency accounting, limitations and what outcomes would support or refute the hypotheses.

Useful figures would be a causal architecture schematic; a within-context gain distribution/confirmed selection plot; and a matched control-performance plot with all reader controls. An attention visualization alone is not evidence of successful memory reasoning. The teacher's best score should demonstrate a usable reference, not carry the paper's main novelty claim.

A focused related-work and novelty audit is still needed for the manuscript, especially against hierarchical visual memory, token selection/compression and action-conditioned retrieval. This status report is not a comprehensive literature review; it should not be used to invent priority claims or unverified citations.

### Claims ChatGPT should not write as established results

- “Chronotree outperforms flat retrieval,” “learned routing improves task success,” or “packet supervision solves memory selection.”
- “We retain teacher performance with 128 tokens,” or a compression ratio based only on token counts without history-length and cost measurements.
- “The policy learns counting/object permanence” from aggregate success or history erasure alone.
- “The gains follow a power law.” No such fit has been established.
- “The entire system is trained from scratch.” It uses pretrained frozen CLIP visual features.
- “The student is trained on teacher-generated actions.” It uses expert FM targets.
- “All students completed the matched 100k protocol,” or “95k development is final confirmation.”
- “We beat pi0.5 / official RoboMME baselines.” No matched comparison is established here.
- “Additional experiments will improve results.” They may instead explain limitations; that can still be scientifically valuable.

## 16. Evidence, reproducibility and remaining bookkeeping

### Fixed identities

| Artifact | Identity |
|---|---|
| Accepted 140k teacher | `d17dee6cfe70caae8ff8d1013b0fe50aee01d1cd816feda4a25f0f4d388c0d34` |
| S_STD95k used by current routers | `c8513470c08780062bcca52f1d008346fb2ac1bed9c99ae544ac6aedea92f3a4` |
| Old 90k compact, 104k-teacher lineage | `4fe22fd00fbc64dc740ba046d6ce1e58ade2a70580f8792e152477caad316427` |
| Expert-utility router study | `6e39ccef225ff3018884cb8e0c0c938ec29f6516a2193c5a6378dd75a38e8436` |
| Copied utility-label dataset | `14e2f7de67b1fac02af5ae51b26f26d691f9780314374c2ad54d734179174dc9` |

The accepted teacher is frozen on the HPC at `runs/memory_fv140k_seed0/seed0/teacher/selected.pt`. New learned-token/hierarchy caches belong to that exact teacher; older 104k-derived encodings cannot be substituted. Raw prepared geometry and frozen CLIP sidecars are separate from teacher-specific learned token caches.

### Main sources and artifacts

| Material | Location / scope |
|---|---|
| Original scientific contract | [PROMPT_CHRONOTREE.md](PROMPT_CHRONOTREE.md) |
| Utility hypotheses and later amendments | [chronotree_router_utility_addendum.md](chronotree_router_utility_addendum.md) |
| Accepted teacher and matched-student protocol | [docs/refinement_utility_teacher140k.md](docs/refinement_utility_teacher140k.md) |
| Why the utility comparison uses 95k | [docs/refinement_utility_b200.md](docs/refinement_utility_b200.md) |
| Three-student utility results | [docs/report.md](docs/report.md); copied HPC analysis, not this handoff |
| Router pilot, routes and rollout workflow | [docs/utility_router_pilot.md](docs/utility_router_pilot.md) |
| Six complete expanded router evaluations plus stale FLAT-packet attempt | `runs/utility_router_std95k_160ep/` |
| Generated-chunk report on HPC | `runs/utility140k_generated95k/generated_plan_results/` |
| Router fits and individual-choice results on HPC | `runs/utility_router_std95k/fits/` |
| Local gain distribution and visualizations | `runs/chronotree_gain_distribution/` |
| Completed real-label within-context audit | `runs/chronotree_context_audit/` |
| New preference comparison and commands | [docs/utility_router_preferences.md](docs/utility_router_preferences.md) |
| Older detailed diagnostics | [PROJECT_HANDOFF_FOR_CHATGPT.md](PROJECT_HANDOFF_FOR_CHATGPT.md) and its linked reports |

The generated-action and full-route numerical reports were also retained in user-pasted attachments `211cd816-620b-4d5b-be23-aa6b78103c1e/Pasted text.txt` and `c1005f0b-f720-4dd7-ab90-392db308fa06/Pasted text.txt` under `/home/rvalperga/.codex/attachments/`. They are completed HPC output, not experiments rerun for this handoff. Generated data, checkpoints and HTML assets are ignored by Git and will not accompany this Markdown automatically.

Training/evaluation infrastructure includes immutable snapshots, source/config/cache identities, checksum-validated worker receipts, resumable parallel simulation, local progress metrics and W&B telemetry. Compact training uses cached teacher encodings and precomputed hierarchy arrays; raw-descriptor prefetch and pinned asynchronous transfers serve teacher training. These engineering changes made the experiments practical but are not a measured scientific speedup over a matched baseline.

Before publication, collect the later FLAT-packet retry's episode artifacts, finish any newly launched preference results, verify endpoint/source identities, and compute paired uncertainty from the actual evaluation records. Preserve all denominators, selection rules, failed arms and intervention limitations. Final test-seed results, training-seed replication and a complete quality-versus-cost frontier are **not yet available**.

**Instruction to the writing assistant:** use the positive preliminary results to establish feasibility, the negative and mixed results to motivate discriminating hypotheses, and the prepared experiments to explain how the remaining claims will be tested. Do not turn planned outcomes into completed evidence.
