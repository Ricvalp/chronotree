"""Synthetic file and scheduler fixtures for the frozen-reader A/B campaign."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

spec = importlib.util.spec_from_file_location(
    "benchmark_frozen_students", Path(__file__).resolve().parents[1] / "hpc/benchmark_frozen_students.py"
)
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


@pytest.fixture
def bench_site(tmp_path):
    repo = tmp_path / "synthetic repo"
    hierarchy = repo / "hierarchy"
    hierarchy.mkdir(parents=True)
    tasks = ["BinFill", "VideoUnmask"]
    (hierarchy / "manifest.json").write_text(json.dumps({"identity": {"leaf_root": str(repo / "leaves")},
                                                          "tasks": tasks}))
    for arm in ("a2a_01", "a2a_02"):
        config = repo / "hpc/generated" / arm / "config.yaml"
        config.parent.mkdir(parents=True)
        config.write_text(yaml.safe_dump({"training": {"hierarchy_cache_root": str(hierarchy)}}))
    site = repo / "site.env"
    site.write_text(f'STMEM_REPO_ROOT="{repo}"\n')
    return repo, ["--site", str(site), "--packed-root", str(repo / "packed")]


def test_dry_run_and_status_do_not_write_or_submit(bench_site, monkeypatch, capsys):
    repo, args = bench_site
    before = set(repo.rglob("*"))
    monkeypatch.setattr(campaign.subprocess, "check_output", lambda *a, **kw: pytest.fail("unexpected submission"))
    campaign.main(args)
    output = capsys.readouterr().out
    assert "prepare_frozen_reader.sbatch" in output and output.count("benchmark_frozen_reader.sbatch") == 2
    campaign.main([*args, "--status"])
    assert '"not_started"' in capsys.readouterr().out
    assert before == set(repo.rglob("*"))


def test_submit_build_and_sequential_matched_runs(bench_site, monkeypatch):
    repo, args = bench_site
    commands = []

    def sbatch(args, cwd, env, text):
        assert text and cwd == repo and Path(env["STMEM_CODE_ROOT"]) == campaign.CODE
        commands.append(args)
        return str(100 + len(commands)) + ";cluster"

    monkeypatch.setattr(campaign.subprocess, "check_output", sbatch)
    campaign.main([*args, "--submit"])
    assert len(commands) == 3 and "--array=0-1%2" in commands[0] and "--gres=gpu:b200:1" in commands[0]
    assert "--dependency=afterok:101" in commands[1]
    assert "--dependency=afterok:101,afterany:102" in commands[2]
    assert all((campaign.CODE / "hpc/jobs" / name).is_file()
               for name in ("prepare_frozen_reader.sbatch", "benchmark_frozen_reader.sbatch"))
    commands.clear()
    monkeypatch.setattr(campaign, "packed_array_status", lambda *_: {"status": "incomplete", "missing_tasks": ["VideoUnmask"]})
    campaign.main([*args, "--submit", "--cpu-partition", "defq"])
    assert "--array=1%1" in commands[0] and "--partition=defq" in commands[0]
    assert all(not arg.startswith("--gres") for arg in commands[0])
    monkeypatch.setattr(campaign, "packed_array_status", lambda *_: {"status": "complete"})
    monkeypatch.setattr(campaign, "validate_packed_arrays", lambda *_: {})
    commands.clear()
    campaign.main([*args, "--submit"])
    assert len(commands) == 2 and "--dependency=afterany:101" in commands[1]
