"""Fixed, target-free inference probes; never alter the training forward pass."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from stmem.config import uses_live_student_tokenizer
from stmem.models.attention_diagnostics import CrossAttentionDiagnostics, GROUP_NAMES
from stmem.models.policy import choose_records
from stmem.tracking import _preserve_rng


def context_groups(evidence, records, device, *, current_state_enabled=True, clock_enabled=True):
    """Exactly the token order produced by MemoryPolicy.context, without padding."""
    ids = {name: index for index, name in enumerate(GROUP_NAMES)}
    groups = [ids["current_visual"]] * len(evidence.current_records)
    if current_state_enabled:
        groups.append(ids["current_state"])
    groups.append(ids["goal"])
    if clock_enabled:
        groups.append(ids["clock"])
    groups.extend(
        ids["history_visual" if record.modality == "visual" else "history_event"] for record in records
    )
    return torch.tensor(groups, dtype=torch.long, device=device)


def mean_metrics(rows):
    """Average only defined conditional entropies; mass includes empty groups."""
    result = {}
    for key in sorted({key for row in rows for key in row}):
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            result[key] = sum(values) / len(values)
    return result


class PolicyAttention:
    def __init__(self, cfg, policy, tracker, scenes, *, stage, every, cache=None, precision="fp32"):
        self.cfg, self.policy, self.tracker, self.scenes = cfg, policy, tracker, scenes
        self.stage, self.every, self.cache, self.precision = stage, every, cache, precision
        self.enabled = tracker.enabled and every > 0 and stage in ("teacher", "compact")
        self.method = "FULL" if stage == "teacher" else "UNIFORM"
        training = cfg["training"]
        self.specialist = (
            stage == "compact" and (training.get("student_initialization") == "teacher" or uses_live_student_tokenizer(cfg))
            and training.get("context_mix") in ({"tree": 1.0}, {"flat": 1.0})
        )
        if self.specialist and uses_live_student_tokenizer(cfg) and cache is not None:
            raise ValueError("A live-tokenizer attention probe requires the current student's encoder")
        if self.specialist:
            self.method = next(name.upper() for name, weight in cfg["training"]["context_mix"].items() if weight)
        self.fixed_inputs = {}
        self.seconds, self.events = 0.0, 0
        if tracker.enabled:
            tracker.summary(
                {
                    "attention/protocol": {
                        "version": "fixed_inference_cross_attention_v1",
                        "enabled": self.enabled,
                        "every_optimizer_steps": every,
                        "examples": scenes.count,
                        "selection": "same_fixed_training_examples_as_pointcloud_diagnostics",
                        "context_method": self.method,
                        "specialist_frontier": (
                            "one_target_free_random_frontier_per_fixed_scene"
                            if self.specialist else None
                        ),
                        "synthetic_diagnostic": scenes.data.synthetic,
                        "flow_evaluation": "last_euler_step",
                        "averaging": "per_head_query_then_layers_then_scenes",
                        "encoder_precision": "fp32",
                        "decoder_precision": precision,
                        "mass_baseline": "uniform_over_valid_context_tokens",
                        "entropy": "conditional_within_group_divided_by_log_token_count",
                        "empty_group_entropy": "undefined_omitted",
                        "singleton_entropy": 0,
                        "perceiver_note": "disabled: resampled tokens mix visual and event modalities",
                    }
                }
            )

    def _specialist_context(self, index, inputs):
        """One fixed random read, including for the best-of-K training arm.

        Learned tokenizer outputs are rebuilt on every observation. A frozen
        teacher's selected inputs may be reused, but the student's adapter,
        clock and decoder always run with their current weights.
        """
        from stmem.models.batched_policy import batch_context, pack_policy_batch, records_bank

        policy = self.policy
        if self.cache is None:
            if index not in self.fixed_inputs:
                from stmem.models.random_tree_batch import prepare_tree_cut

                packed = pack_policy_batch(
                    [inputs], policy.encoder.block_size, model_config=self.cfg["model"]
                )
                # The cut depends only on the observed geometry and this fixed seed.
                # Reuse it across probes while re-encoding content at every step.
                packed.tree_cut = prepare_tree_cut(self.cfg, packed, [index])
                self.fixed_inputs[index] = packed
            packed = self.fixed_inputs[index]
            context, bias, _ = batch_context(
                policy, packed.metadata, packed_batch=packed, tree_positions=[index],
            )
            # The live TREE and FLAT compact readers both have visual-only history.
            # Padded current centers are excluded by the decoder bias.
            current_width = policy.encoder.current_tokens
            history_width = context.shape[1] - current_width - 2 - int(policy.current_state_enabled)
            history = ["history_visual"] * history_width
        else:
            from stmem.training.cached_loader import selected_context
            from stmem.training.cached_policy import CachedPolicyForward

            if index not in self.fixed_inputs:
                evidence = self.cache.evidence(inputs)
                records = selected_context(evidence, self.cfg, index)
                clocks = torch.tensor([[evidence.clocks["conditioning"], evidence.clocks["execution"]]])
                state = inputs.current
                batch = SimpleNamespace(
                    positions=(index,), current=records_bank(policy, [evidence.current_records], clocks),
                    history=records_bank(policy, [records], clocks), text=evidence.text[None],
                    current_state=torch.cat((state.proprio, state.previous_action,
                                             state.proprio.new_tensor([state.action_available])))[None],
                    clocks=clocks, history_leaf_counts=torch.tensor([len(evidence.archive.leaves)]),
                )
                history = ["history_visual" if r.modality == "visual" else "history_event" for r in records]
                self.fixed_inputs[index] = (batch, history)
            batch, history = self.fixed_inputs[index]
            context, bias, _ = CachedPolicyForward(policy).context(batch)
            current_width = batch.current.valid.shape[1]
        names = ["current_visual"] * current_width
        if policy.current_state_enabled:
            names.append("current_state")
        names.extend(["goal", "clock", *history])
        groups = torch.tensor([GROUP_NAMES.index(name) for name in names], device=policy.device)
        return context[0], bias[0], groups

    def log(self, step):
        if not self.enabled:
            return
        started = time.perf_counter()
        policy = self.policy
        modes = [(module, module.training) for module in policy.modules()]
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[self.precision]
        calls = 1 if self.cfg["model"].get("decoder") == "regression" else self.cfg["model"]["flow_steps"]
        examples = []
        with _preserve_rng():
            try:
                policy.eval()
                with torch.inference_mode():
                    if self.scenes.decisions is None:
                        self.scenes.decisions = self.scenes._examples()
                    for index, decision in enumerate(self.scenes.decisions):
                        inputs = replace(
                            decision,
                            target_chunk=torch.zeros_like(decision.target_chunk),
                            target_valid=torch.zeros_like(decision.target_valid),
                        )
                        with torch.autocast(policy.device.type, enabled=False):
                            if self.specialist:
                                context, bias, groups = self._specialist_context(index, inputs)
                                context_size = int(torch.isfinite(bias).sum())
                            else:
                                evidence = self.cache.evidence(inputs) if self.cache else policy.encode(inputs)
                                records = choose_records(evidence, self.method, self.cfg["model"]["budget"]).records
                                groups = context_groups(
                                    evidence, records, policy.device,
                                    current_state_enabled=policy.current_state_enabled,
                                    clock_enabled=policy.clock_enabled,
                                )
                                context_size = len(groups)
                        noise_seed = self.cfg["seed"] * 1009 + index
                        noise = torch.randn(
                            (self.cfg["model"]["horizon"], 8),
                            generator=torch.Generator().manual_seed(noise_seed),
                        ).to(policy.device)
                        with (
                            torch.autocast(policy.device.type, dtype=dtype, enabled=self.precision != "fp32"),
                            CrossAttentionDiagnostics(
                                policy.decoder, groups, capture_on_call=calls
                            ) as capture,
                        ):
                            if self.specialist:
                                action = policy.decoder.integrate(context, bias, steps=calls, noise=noise)
                                prediction = policy.normalizer.denormalize(action)
                            else:
                                prediction = policy.predict(evidence, records, noise=noise)
                        if not torch.isfinite(prediction).all():
                            raise FloatingPointError("Nonfinite fixed-scene attention probe prediction")
                        examples.append(
                            {
                                "scene": index,
                                "task": decision.task,
                                "episode_id": decision.episode_id,
                                "decision_index": decision.index,
                                "conditioning_frames": len(decision.conditioning),
                                "execution_history_frames": len(decision.execution_prefix),
                                "fixed_noise_seed": noise_seed,
                                "context_method": self.method,
                                "context_tokens": context_size,
                                "metrics": capture.metrics(),
                                "layers": capture.layer_metrics(),
                            }
                        )
            finally:
                for module, training in modes:
                    module.training = training
        # Metric conversion completes GPU work before this timing is recorded.
        elapsed = time.perf_counter() - started
        self.seconds += elapsed
        self.events += 1
        metrics = mean_metrics([example["metrics"] for example in examples])
        row = {
            "step": int(step),
            "attempt": self.tracker.identity.get("attempt"),
            "seconds": elapsed,
            "flow_time": None if self.cfg["model"].get("decoder") == "regression" else (calls - 1) / calls,
            "examples": examples,
            "metrics": metrics,
        }
        directory = Path(self.tracker.directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "attention.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.tracker.log(
            {
                **{f"attention/{key.replace('/', '_')}": value for key, value in metrics.items()},
                "attention/seconds": elapsed,
                "attention/scenes": len(examples),
            },
            step=step,
        )
        self.tracker.summary({"attention/seconds_total": self.seconds, "attention/events": self.events})
