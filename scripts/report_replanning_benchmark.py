#!/usr/bin/env python3
"""Combine structural replanning timings and independently measured perception."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_samples(path):
    samples = path.parent / "samples.jsonl"
    return [json.loads(line) for line in samples.read_text().splitlines() if line.strip()] if samples.exists() else []


def observed_range(samples, reader, seconds, shared):
    values = [row["decision_seconds"] + shared for row in samples
              if row["reader"] == reader and np.isclose(row["history_seconds"], seconds)]
    if not values:
        return None
    return {"samples": len(values), "min_seconds": min(values), "max_seconds": max(values),
            "min_replanning_hz": 1 / max(values), "max_replanning_hz": 1 / min(values),
            "shared_perception_mean_held_fixed": True}


def gpu_sharing(metadata):
    own_pid = metadata.get("timing_pid")
    if own_pid is None:
        return None, []
    others = set()
    for key in ("gpu_processes_before", "gpu_processes_after"):
        if key not in metadata:
            return None, []
        for line in metadata[key].splitlines():
            value = line.split(",", 1)[0].strip()
            if value.isdigit() and int(value) != int(own_pid):
                others.add(int(value))
    return bool(others), sorted(others)


def shell_command(parts):
    separator = " " + chr(92) + "\n  "
    return separator.join(shlex.join(part) for part in parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--perception", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, help="Optional repeat sweep illustrating timing variation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text())
    perception = json.loads(args.perception.read_text())
    meta, proto = benchmark["metadata"], perception["protocol"]
    if benchmark["metadata"]["execute_targets"] != perception["protocol"]["execute_targets"]:
        raise ValueError("Perception and routing must use the same execution horizon")
    shared = perception["estimated_shared_seconds_per_replan"]
    if shared is None or not np.isfinite(shared) or shared < 0:
        raise ValueError("Full raw RGBD perception measurement is required")
    samples = load_samples(args.benchmark)
    times = sorted({row["history_seconds"] for value in benchmark["summary"].values() for row in value["profile"]})
    end_time = max(times)
    if any(not np.isclose(value["profile"][-1]["history_seconds"], end_time)
           for value in benchmark["summary"].values()):
        raise ValueError("All readers must reach the same final history length")
    if not np.isclose(meta["last_history_seconds"], end_time):
        raise ValueError("Metadata and measured endpoint disagree")
    native_hz = proto.get("native_nominal_hz")
    observation_hz = meta.get("retained_observation_hz", native_hz / proto["observation_stride"] if native_hz else None)
    target_hz = native_hz / proto["action_stride"] if native_hz else None
    leaves_per_frame = meta.get("history_leaves_per_frame", proto["history_tokens_per_full_block"] / proto["block_frames"])
    end_samples = [row for row in samples if np.isclose(row["history_seconds"], end_time)]
    leaf_counts = {row["history_leaves"] for row in end_samples}
    if len(leaf_counts) > 1:
        raise ValueError("Readers do not share the same final archive leaves")
    end_leaves = next(iter(leaf_counts)) if leaf_counts else None
    end_frames = end_leaves / leaves_per_frame if end_leaves is not None else None
    interval, execute = meta["replan_interval_seconds"], meta["execute_targets"]
    if interval <= 0 or (target_hz and not np.isclose(interval, execute / target_hz)):
        raise ValueError("Execution horizon and temporal cadence disagree")
    proxy = "initialized" in meta["router"].lower() or "proxy" in meta["router"].lower()
    shared_gpu, other_pids = gpu_sharing(meta)
    gpu_status = ("Other compute processes observed" if shared_gpu else
                  "No other compute process observed at endpoints" if shared_gpu is False else
                  "GPU sharing not established")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = {}
    for reader, result in benchmark["summary"].items():
        end = result["profile"][-1]
        rows[reader] = {
            "average_seconds": result["average_seconds"] + shared,
            "end_seconds": result["end_seconds"] + shared,
            "average_replanning_hz": 1 / (result["average_seconds"] + shared),
            "end_replanning_hz": 1 / (result["end_seconds"] + shared),
            "average_decoder_seconds": result["average_components"]["flow_decode"],
            "end_decoder_seconds": end["components"]["flow_decode"],
            "average_components_seconds": {**result["average_components"], "shared_perception": shared},
            "end_components_seconds": {**end["components"], "shared_perception": shared},
            "endpoint_observed_range": observed_range(samples, reader, end_time, shared),
            "endpoint_context_tokens": sorted({row["context_tokens"] for row in end_samples if row["reader"] == reader}),
            "sampled_lengths_exceeding_replan_interval": sum(row["seconds"] + shared > interval for row in result["profile"]),
        }
    result = {"scope": "structural estimate, not trained-router closed-loop timing or uncontended maximum",
              "benchmark_source": str(args.benchmark.resolve()),
              "perception_source": str(args.perception.resolve()), "results": rows,
              "protocol": {"history_endpoint_seconds": end_time, "sampled_history_seconds": times,
                           "endpoint_history_frames": end_frames, "endpoint_history_leaves": end_leaves,
                           "flow_steps": meta["flow_steps"], "router": meta["router"],
                           "averaging": benchmark.get("averaging"),
                           "averaging_grid": meta.get("average_replan_times_seconds", benchmark.get("averaging_grid", meta.get("averaging_grid"))),
                           "other_compute_processes_observed": shared_gpu, "other_compute_pids": other_pids}}
    comparison = json.loads(args.comparison.read_text()) if args.comparison else None
    if comparison:
        if comparison["metadata"]["execute_targets"] != execute:
            raise ValueError("Comparison uses a different execution horizon")
        result["repeat_sweep_source"] = str(args.comparison.resolve())
        result["repeat_sweep_history_endpoint_seconds"] = comparison["metadata"]["last_history_seconds"]
        result["repeat_sweep_end_seconds"] = {reader: row["end_seconds"] + shared
                                              for reader, row in comparison["summary"].items()}
    (args.output / "combined.json").write_text(json.dumps(result, indent=2))
    labels = {reader: "Full-history teacher" if reader == "FULL" else f"Student + {reader}" +
              (" (proxy)" if proxy else " (trained router)") for reader in rows}
    colors = {"FULL": "#355C7D", "TREE": "#C76C35", "FLAT": "#559B83"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for reader, profile in benchmark["summary"].items():
        x = [r["history_seconds"] for r in profile["profile"]]
        full = [r["seconds"] + shared for r in profile["profile"]]
        decoder = [1000 * r["components"]["flow_decode"] for r in profile["profile"]]
        axes[0].plot(x, full, color=colors[reader], marker=".", label=labels[reader])
        axes[1].plot(x, decoder, color=colors[reader], marker=".")
        spreads = [observed_range(samples, reader, seconds, shared) for seconds in x]
        if all(spread is not None for spread in spreads):
            axes[0].fill_between(x, [spread["min_seconds"] for spread in spreads],
                                 [spread["max_seconds"] for spread in spreads], color=colors[reader], alpha=.12)
    for axis in axes:
        axis.set_xlabel("Synthetic execution-history duration (s)")
        axis.grid(alpha=.2)
        axis.set_xlim(0, benchmark["metadata"]["last_history_seconds"])
    axes[0].set_ylabel("Estimated total time per replan (s)")
    axes[1].set_ylabel("Action decoder only (ms)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle(f"{meta['gpu']} · {meta['flow_steps']} FM steps\n{gpu_status} · synthetic history · provisional", fontsize=9)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(args.output / f"latency.{suffix}", dpi=200)
    plt.close(fig)
    horizon = meta.get("horizon")
    horizon_text = f"{horizon} predicted targets" if horizon is not None else "predicted horizon not recorded in this artifact"
    cadence_text = (f"{target_hz:g} Hz target cadence and {observation_hz:g} Hz retained observations"
                    if target_hz is not None and observation_hz is not None else "cadence not recorded")
    leaves_text = (f"{end_frames:g} historical frames, {end_leaves:,} fine leaves"
                   if end_frames is not None else "frame/leaf counts unavailable without samples.jsonl")
    grid = meta.get("average_replan_times_seconds", benchmark.get("averaging_grid", meta.get("averaging_grid")))
    if isinstance(grid, list) and grid:
        grid_text = f" The episode average uses {len(grid)} replans from {min(grid):g} to {max(grid):g} seconds; the final {end_time:g}-second state is reported separately."
    else:
        grid_text = "" if grid is None else f" Averaging grid metadata: `{json.dumps(grid, sort_keys=True)}`."
    gpu_note = (f"Other compute process IDs {other_pids} were observed at a measurement endpoint." if shared_gpu else
                "No other compute process was observed in the start/end process listings after excluding the timing process itself. Display workloads and activity between snapshots are not ruled out." if shared_gpu is False else
                "The artifact does not establish whether other compute processes shared the device; endpoint process listings alone cannot establish uninterrupted exclusivity.")
    lines = ["# Workstation replanning latency diagnostic", "",
             f"Hardware recorded in the benchmark: **{meta['gpu']}**; PyTorch {meta['torch']}.",
             "This is an **architecture/runtime estimate**, not a trained-router closed-loop benchmark or a clean maximum-throughput measurement.", "",
             "## Protocol and limitations", "",
             f"- {meta['flow_steps']} Euler flow-matching steps; {horizon_text}; {cadence_text}.",
             f"- {execute} executed targets per replan ({interval:g} seconds nominally). Workload: {meta['history']}.",
             f"- {leaves_per_frame:g} historical leaves per retained frame. The measured structural sweep reaches **{end_time:g} seconds**: {leaves_text}. No endpoint extrapolation is used.",
             "- Endpoint context sizes: " + "; ".join(f"{reader}={','.join(map(str, row['endpoint_context_tokens'])) or 'not recorded'}"
                                                      for reader, row in rows.items()) + ".",
             "- Synthetic latent contents and geometry, with causal times and production archive/index/reader/adapter/decoder code. No future observations and exact leaf coverage checks.",
             f"- Actual teacher checkpoint: step {meta['teacher_step']}; student checkpoint: step {meta['student_step']}. Their architectural shapes match. Router status: {meta['router']}.",
             f"- Read adapter/decoder precision: {meta['precision']}. Real-frame encoders: {proto['encoder_precision']}; CLIP: {proto['clip_precision']}. "
             f"Structural timing uses {meta['cpu_threads']} CPU threads; perception uses {perception['hardware']['threads']}. Archive: {proto['archive_device']}.",
             f"- {meta['warmups']} warmup(s) and {meta['repeats']} timed repeats at each sampled history length. Each component synchronizes CUDA. "
             + benchmark.get("averaging", "See structural timing artifact for averaging details.") + grid_text,
             f"- Measurement start: {meta.get('created_utc', 'not recorded')}; sample order: {meta.get('sample_order', 'not recorded')}; order seed: {meta.get('sample_order_seed', 'not recorded')}.",
             f"- Shared perception is independently measured on genuine {perception['task']} RGBD frames and added to structural decision-path timings. This is a composite estimate, not an uninterrupted real episode.",
             f"- {gpu_note} Observed variation can reflect transfer/launch overhead and device scheduling; no specific external cause or clean maximum-frequency bound is established.",
             "- Model loading, startup conditioning, disk I/O, simulator physics/rendering, and execution of robot motion are excluded. There is no conditioning video in this workload. Later incremental binary-counter merges are not included in the short perception-window measurement; long-history archive scans and storage accounting are included in the structural timings.", "",
             "## Estimated total inference cost", "",
             "| Method | Average latency | End latency | Average replans/s | End replans/s |",
             "|---|---:|---:|---:|---:|"]
    for reader, row in rows.items():
        lines.append(f"| {labels[reader]} | {row['average_seconds']:.3f} s | {row['end_seconds']:.3f} s | {row['average_replanning_hz']:.3f} | {row['end_replanning_hz']:.3f} |")
    lines += ["", "**These are conditional observations, not maximum control frequencies or paper-ready efficiency claims.**",
              "Endpoint min–max ranges use raw structural repeats while keeping the separately measured perception mean fixed. They do not propagate perception uncertainty and are not confidence intervals.", "",
              "| Method | Endpoint repeats | Observed latency range | Observed replans/s range |",
              "|---|---:|---:|---:|"]
    for reader, row in rows.items():
        spread = row["endpoint_observed_range"]
        if spread:
            lines.append(f"| {labels[reader]} | {spread['samples']} | {spread['min_seconds']:.3f}–{spread['max_seconds']:.3f} s | {spread['min_replanning_hz']:.3f}–{spread['max_replanning_hz']:.3f} |")
        else:
            lines.append(f"| {labels[reader]} | unavailable | samples.jsonl not available | unavailable |")
    if comparison:
        comparison_end = comparison["metadata"]["last_history_seconds"]
        lines += ["", f"The optional comparison sweep ends at {comparison_end:g} seconds of history. "
                  + ("This matches the main sweep endpoint." if np.isclose(comparison_end, end_time) else
                     "Its endpoint differs, so endpoint latencies are not a matched comparison."),
                  "Comparison endpoint composite latencies: " + "; ".join(f"{reader}: {value['end_seconds'] + shared:.3f} s"
                      for reader, value in comparison["summary"].items()) + ". Its episode average is not substituted into the main table."]
        groups = {}
        for sample in load_samples(args.comparison):
            if sample["reader"] == "FULL":
                groups.setdefault(sample["history_seconds"], []).append(sample["component_seconds"]["transfer_and_adapter"])
        variations = [(max(values) / min(values), seconds, min(values), max(values))
                      for seconds, values in groups.items() if len(values) > 1 and min(values) > 0]
        if variations:
            ratio, seconds, minimum, maximum = max(variations)
            lines += [f"The largest within-length FULL transfer/adapter range in that sweep is at {seconds:g} seconds: "
                      f"{minimum:.3f}–{maximum:.3f} s ({ratio:.2f}×). This quantifies observed variation; it does not identify its cause."]
    lines += ["", f"These are **chunk-replanning rates**. The requested schedule needs {1/interval:g} replans/s "
              f"({execute} targets every {interval:g} s). " + "; ".join(
                  f"{reader} exceeds this latency allowance at {row['sampled_lengths_exceeding_replan_interval']}/{len(benchmark['summary'][reader]['profile'])} sampled lengths"
                  for reader, row in rows.items()) + ".",
              (f"The model target cadence remains {target_hz:g} Hz; the nominal native controller cadence is {native_hz:g} Hz. Neither equals replanning rate."
               if target_hz is not None else "Target and native controller cadences are not recorded."), "",
              "## Components", "", "All values below are milliseconds, average / final state.", "",
              f"| Method | RGBD + CLIP + incremental encoding | Routing/indexing | Transfer + metadata adapter | {meta['flow_steps']}-step decoder | Storage instrumentation |",
              "|---|---:|---:|---:|---:|---:|"]
    for reader, row in rows.items():
        cols = [labels[reader]]
        for key in ("shared_perception", "routing", "transfer_and_adapter", "flow_decode", "storage_accounting"):
            cols.append(f"{1000*row['average_components_seconds'][key]:.1f} / {1000*row['end_components_seconds'][key]:.1f}")
        lines.append("| " + " | ".join(cols) + " |")
    raw = perception["timings"]["raw_rgbd_clip_centers_and_cpu_frame"]["mean_seconds"]
    encoded = perception["timings"]["retained_observation_window_update_and_current"]["mean_seconds"]
    lines += ["", f"The shared estimate is {execute} × {raw*1000:.1f} ms raw preprocessing plus {encoded*1000:.1f} ms for the retained-observation streaming window and current encoding: {shared*1000:.1f} ms per replan.", "",
              "## Interpretation", "",
              "The current FULL implementation assembles metadata and transfers individual records to the GPU. The compact policy avoids most of those per-record transfers, but the experimental router rebuilds a CPU index over the entire archive and repeatedly scores packet proposals. It therefore does not have constant end-to-end inference cost. The component table quantifies their relative contributions for this run.", "",
              "The observed total speedup must not be presented as an intrinsic attention or architectural speedup: much of it reflects avoidable implementation overhead in the teacher. A fair optimized comparison needs bulk metadata/latent transfers for FULL and a persistent incremental archive index for the router, followed by matched measurements with the actual selected checkpoints on an otherwise idle GPU.", "",
              "![Latency profile](latency.png)", "", "Shading, when available, shows repeat minima/maxima with the shared perception mean fixed.", "",
              "## Reproduction", "", "Use fresh output directories. These commands reproduce recorded settings, not concurrent activity elsewhere on the machine.", "", "```bash"]
    command = [["uv", "run", "python", "scripts/benchmark_replanning.py"],
               ["--teacher", meta["teacher_checkpoint"]], ["--student", meta["student_checkpoint"]],
               ["--seconds", ",".join(format(value, ".12g") for value in times)],
               ["--readers", *rows], ["--flow-steps", str(meta["flow_steps"])],
               ["--precision", meta["precision"], "--cpu-threads", str(meta["cpu_threads"])],
               ["--warmups", str(meta["warmups"]), "--repeats", str(meta["repeats"])]]
    if meta.get("router_initialization_seed_override") is not None:
        command.append(["--router-seed", str(meta["router_initialization_seed_override"])])
    if meta.get("router_checkpoint"):
        command.append(["--router", str(meta["router_checkpoint"])])
    elif not proxy:
        lines += ["# Original trained-router path was not recorded: replace this placeholder."]
        command.append(["--router", "REQUIRED_ORIGINAL_ROUTER_CHECKPOINT"])
    if "sample_order" in meta:
        command.append(["--order", str(meta["sample_order"])])
    if "sample_order_seed" in meta:
        command.append(["--order-seed", str(meta["sample_order_seed"])])
    command.append(["--output", "runs/inspection/latency_reproduction/structural"])
    lines += [shell_command(command), "", shell_command([
        ["uv", "run", "python", "scripts/benchmark_online_perception.py"],
        ["--checkpoint", perception["checkpoint"]],
        ["--device", perception["hardware"]["device"], "--execute-targets", str(execute)],
        ["--warmup", str(proto["warmup"]), "--repeats", str(proto["repeats"]), "--threads", str(perception["hardware"]["threads"])],
        ["--episode", perception["episode"], "--start-source-index", str(min(proto["source_indices"]))],
        ["--output", "runs/inspection/latency_reproduction/perception.json"]]), "", shell_command([
        ["uv", "run", "python", "scripts/report_replanning_benchmark.py"],
        ["--benchmark", "runs/inspection/latency_reproduction/structural/results.json"],
        ["--perception", "runs/inspection/latency_reproduction/perception.json"],
        ["--output", "runs/inspection/latency_reproduction/report"]]), "```", ""]
    (args.output / "report.md").write_text("\n".join(lines))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
