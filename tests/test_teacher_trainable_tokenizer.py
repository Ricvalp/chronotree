"""Transfer diagnostics using synthetic RGB/CLIP sidecars and tiny CPU policies."""

import json
from copy import deepcopy

import pytest
import torch

from stmem.models.policy import MemoryPolicy
from stmem.training.checkpoints import file_sha256
from stmem.training.runtime import load_checkpoint
from test_batched_training import _run, _write_config
from test_frozen_feature_cache import cache_input, prepare  # noqa: F401
from test_training_continuation import cpu_training  # noqa: F401


def _transfer_inputs(inputs, reader, tmp_path):
    cfg, _, _, _ = inputs
    prepare(inputs)
    cfg["paths"]["run_root"] = str(tmp_path / "training")
    cfg["tracking"].update(enabled=False, scenes={"enabled": False})
    cfg["model"].update(proprioception_mode="none", condition_on_previous_commands=False,
                        width=16, heads=4, layers=1, text_layers=1)
    teacher_cfg = deepcopy(cfg)
    teacher = MemoryPolicy(teacher_cfg)
    teacher.normalizer.mean.fill_(0.25)
    teacher.normalizer.std.fill_(0.75)
    teacher.normalizer.count.fill_(50)
    weights = teacher.state_dict()
    selected = tmp_path / "selected.pt"
    torch.save({"stage": "teacher", "step": 140_000, "model": weights, "config": teacher_cfg}, selected)
    teacher_sha = file_sha256(selected)
    selected.with_suffix(".selection.json").write_text(json.dumps({"sha256": teacher_sha}))

    cfg["checkpoints"]["teacher"] = str(selected)
    cfg["stage"] = "compact"
    cfg["training"].update(student_initialization="teacher_trainable_tokenizer",
                           context_mix={reader: 1.0}, intermediate_probability=0,
                           steps=2, effective_batch=2, microbatch=2, workers=0)
    return cfg, weights, teacher_sha


@pytest.mark.parametrize("reader", ["tree", "flat"])
def test_fresh_student_trains_teacher_tokenizer_on_live_inputs(
    cpu_training, cache_input, reader, monkeypatch, tmp_path,  # noqa: F811
):
    cfg, weights, teacher_sha = _transfer_inputs(cache_input, reader, tmp_path)
    observed = []

    def check_first_forward(student, args):
        if observed:
            return
        torch.testing.assert_close(student.state_dict(), weights, rtol=0, atol=0)
        assert student.encoder.training and student.decoder.training
        assert not student.text_encoder.training
        assert not any(p.requires_grad for p in student.text_encoder.parameters())
        observed.append(student)

    def new_student(config):
        student = MemoryPolicy(config)
        student.register_forward_pre_hook(check_first_forward)
        return student

    monkeypatch.setattr(cpu_training, "MemoryPolicy", new_student)
    monkeypatch.setattr("stmem.data.cache.FrozenCache", lambda *_: pytest.fail("used a teacher-encoded cache"))
    monkeypatch.setattr(cpu_training.TrainingData, "fit_normalizer",
                        lambda *_: pytest.fail("refitted the teacher action normalizer"))
    assert cpu_training.train_policy(cfg, "compact", attention_every=0) == 0
    assert len(observed) == 1
    directory = tmp_path / "training/seed0/compact"
    metrics = [json.loads(row) for row in (directory / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in metrics] == [1, 2]
    last = load_checkpoint(directory / "last.pt")
    assert last["step"] == 2 and last["provenance"]["dependencies"] == {"teacher": teacher_sha}
    for key in weights:
        if key.startswith(("text_encoder.", "normalizer.")):
            torch.testing.assert_close(last["model"][key], weights[key], rtol=0, atol=0)
    for key in ("encoder.visual.feature_projection.1.weight", "decoder."):
        assert any(not torch.equal(last["model"][name], before)
                   for name, before in weights.items() if name.startswith(key))


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_two_rank_transfer_trains_live_flat(cache_input, tmp_path):  # noqa: F811
    cfg, weights, teacher_sha = _transfer_inputs(cache_input, "flat", tmp_path)
    config = _write_config(tmp_path / "live_flat.yaml", cfg)
    result = _run(config, "--attention-every", "0", world=2)
    assert result.returncode == 0, result.stdout + result.stderr
    last = load_checkpoint(tmp_path / "training/seed0/compact/last.pt")
    assert last["step"] == 2 and last["provenance"]["world_size"] == 2
    assert last["sampler"]["next_global_position"] == 4 and len(last["rng_by_rank"]) == 2
    assert last["provenance"]["dependencies"] == {"teacher": teacher_sha}
    projection = "encoder.visual.feature_projection.1.weight"
    assert not torch.equal(last["model"][projection], weights[projection])
