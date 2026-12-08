"""Reproduce the disk-backed descriptor requests of one two-GPU student update."""

from stmem.config import uses_live_student_tokenizer
from stmem.data.feature_cache import FeatureRow
from stmem.models.batched_policy import pack_policy_batch
from stmem.training.data import TrainingData, rank_positions
from stmem.vision.frozen import resolve_visual_features, visual_feature_signature


def build_trace(cfg, *, rank, start_step=9, microbatches=4):
    """Return bounded history/current request groups and their sampler provenance.

    start_step counts completed updates (9 replays inputs for optimizer step 10).
    Only immutable row references and block padding survive batch planning.
    """
    if cfg.get("debug") or cfg["data"].get("synthetic"):
        raise ValueError("This benchmark requires a real, non-debug training configuration")
    if cfg["stage"] != "compact" or not uses_live_student_tokenizer(cfg):
        raise ValueError("Expected a compact student with a trainable tokenizer")
    if cfg["model"].get("history_mode", "full") != "full":
        raise ValueError("Expected a student with full causal history available to its reader")
    if resolve_visual_features(cfg)["mode"] != "clip_rn50_layer1":
        raise ValueError("Expected frozen per-point CLIP descriptors")
    if any(type(x) is not int for x in (rank, start_step, microbatches)):
        raise ValueError("rank, start_step and microbatches must be integers")
    world = 2
    training = cfg["training"]
    positions = rank_positions(start_step, training["effective_batch"], rank, world)
    if start_step >= training["steps"]:
        raise ValueError("start_step must identify an update inside the configured training schedule")
    microbatch = min(training["microbatch"], len(positions))
    available = (len(positions) + microbatch - 1) // microbatch
    if not 1 <= microbatches <= available:
        raise ValueError(f"microbatches must be between 1 and {available} for this rank")
    positions = positions[:microbatches * microbatch]
    model = cfg["model"]
    block_size = model["block_size"]
    block_batch = training.get("encoder_block_batch_size", 32)
    signature = visual_feature_signature(cfg)
    data = TrainingData(cfg)
    groups = []
    try:
        for offset in range(0, len(positions), microbatch):
            batch_positions = positions[offset:offset + microbatch]
            packed = pack_policy_batch(data.sample_positions(batch_positions), block_size, model_config=model)
            blocks = packed.history.visual_features
            history = [
                [row for block in blocks[start:start + block_batch] for row in block]
                for start in range(0, len(blocks), block_batch)
            ]
            if packed.current_visual_feature_signature != signature or (
                blocks and packed.history.visual_feature_signature != signature
            ):
                raise ValueError("Packed descriptor identity differs from the configuration")
            for chunk in [*history, packed.current_visual_features]:
                for row in chunk:
                    if row is not None and (
                        not isinstance(row, FeatureRow)
                        or row.signature != signature
                        or row.point_count != model["points"]
                    ):
                        raise ValueError("Expected disk-backed descriptor rows of the configured identity and shape")
            groups.extend([history, [packed.current_visual_features]])
            del packed
    finally:
        # TrainingData memoizes fully decoded episodes and sampler permutations.
        # Release those process-local references before timing the reader.
        data.episode.cache_clear()
        data._permutation.cache_clear()
    metadata = {
        "rank": rank, "world_size": world, "start_step": start_step, "microbatches": microbatches,
        "sample_positions": positions, "data_identity": data.identity, "sampler_version": data.sampler_version,
        "seed": cfg["seed"], "effective_batch": training["effective_batch"], "microbatch": microbatch,
        "point_count": model["points"], "block_size": block_size, "encoder_block_batch_size": block_batch,
        "budget": model["budget"], "context_mix": training["context_mix"],
        "student_initialization": training["student_initialization"],
        "observation_stride": data.observation_stride, "visual_feature_signature": signature,
    }
    return groups, metadata
