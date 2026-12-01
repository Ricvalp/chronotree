"""CPU-only integration of matched fitting outputs and full-route submission."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from test_utility_router_preferences_hpc import setup, complete_fits, plan_for  # noqa: F401
from hpc import utility_router_preferences as fitting, utility_router_routes as launcher
from stmem.inspection import utility_router_routes as runtime
from stmem.training import utility_router_preferences as backend


def test_preference_routes_preserve_objectives_source_and_matched_controls(setup, monkeypatch):  # noqa: F811
    setup.study["states"] = [{"state_id": str(i), "partition": "development"} for i in range(128)]
    Path(setup.pilot["study"]).write_text(json.dumps(setup.study))
    fitting.main([*setup.args, "--dry-run"])
    plan = plan_for(setup)
    complete_fits(plan)
    comparison = fitting.read_json(plan["manifest"])
    verified = {name: {
        "reader": entry["reader"], "objective": entry["objective"], "target": "packet", "step": 5000,
        "checkpoint": str(Path(entry["output"]) / "last.pt"),
        "sha256": fitting.sha256(Path(entry["output"]) / "last.pt"),
        "experiment_id": comparison["experiment_id"],
    } for name, entry in plan["fits"].items()}
    monkeypatch.setattr(fitting, "verified_fits", lambda p: verified)
    monkeypatch.setattr(backend, "verify_manifest", lambda _: comparison)
    monkeypatch.setattr(launcher, "read_site", fitting.read_site)
    monkeypatch.setattr(launcher, "verify_study_source", lambda *_: {})
    monkeypatch.setattr(launcher, "current_source_snapshot", lambda *_: pytest.fail("Routes must reuse fit source"))
    old_run = subprocess.run
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if len(command) > 2 and "import build_manifest" in command[2]:
            assert kwargs["cwd"] == Path(plan["code_root"])
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
            return SimpleNamespace(stdout=json.dumps(runtime.build_manifest(**json.loads(kwargs["input"]))))
        return old_run(command, **kwargs)
    monkeypatch.setattr(subprocess, "run", run)
    arguments = ["--preference-name", "preference", "--name", "preference_routes"]
    launcher.main([*arguments, "--dry-run"])
    path = setup.repo / "hpc/generated/preference_routes/plan.json"
    route_plan = launcher.read_json(path)
    manifest = launcher.read_json(route_plan["manifest"])
    assert route_plan["code_root"] == plan["code_root"]
    assert manifest["preference_comparison"]["path"] == plan["manifest"]
    assert manifest["protocol"]["methods"] == [*runtime.PREFERENCE_ROUTERS, "tree_random", "flat_random", "uniform"]
    job = launcher.read_json(route_plan["job"])
    script = Path(job["script"]).read_text()
    assert "--array=0-3%4" in script and "--gres=gpu:b200:1" in script
    assert "--cpus-per-task=8" in script and "--mem=64G" in script and "--exclusive" not in script
    assert not any(c[0] == "sbatch" for c in calls)
    launcher.main([*arguments, "--submit"])
    assert sum(c[0] == "sbatch" for c in calls) == 1
    Path(verified["tree_preference"]["checkpoint"]).write_bytes(b"changed synthetic fit")
    with pytest.raises(ValueError, match="input changed"):
        launcher.main([*arguments, "--submit", "--resume"])
    assert sum(c[0] == "sbatch" for c in calls) == 1
