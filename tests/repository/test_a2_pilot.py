"""Offline boundaries of the CPU-only A2 notification pilot."""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.repository.a2_pilot import DUPLICATE, JOB, READY, WAIT, observe, replay

ROOT = Path(__file__).resolve().parents[2]
REPO = "sample/fork"
SHA = "a" * 40


def test_only_the_a2_execution_step_notifies():
    command = [sys.executable, "-X", "utf8", ROOT / ".buildkite/upload_pipeline.py"]
    rendered = subprocess.check_output(command)
    steps = yaml.safe_load(rendered)["steps"][0]["steps"]
    assert [s["key"] for s in steps if "notify" in s] == ["qwen-image-agent-a2"]
    notify, = next(s["notify"] for s in steps if s["key"] == "qwen-image-agent-a2")
    assert notify["github_check"]["name"] == "inferrsi/a2-job"


def receipt_matches(auth, receipt, raw):
    """Check synthetic binding only. The public execution signal cannot prove this."""
    if not raw or hashlib.sha256(raw).hexdigest() != receipt["campaign_result_sha256"]:
        return False
    report = json.loads(raw)
    return (
        auth["authorization"]["inferrsi_revision"] == SHA
        and receipt["baseline_revision"] == auth["baseline_revision"] == "b" * 40
        and report["final"]["attempt_id"] == receipt["final_attempt_id"]
        and report["final"]["binding"]["verified"] is receipt["binding_verified"] is True
        and receipt["final_retest_initiator"] == "agent"
        and report["acceptance"]["verdict"] == receipt["verdict"] == "PASS"
    )


def test_synthetic_receipts_need_the_matching_original():
    raw = json.dumps({
        "final": {"attempt_id": "trial", "binding": {"verified": True}},
        "acceptance": {"verdict": "PASS"},
    }).encode()
    auth = {"authorization": {"inferrsi_revision": SHA}, "baseline_revision": "b" * 40}
    receipt = {
        "baseline_revision": "b" * 40, "campaign_result_sha256": hashlib.sha256(raw).hexdigest(),
        "final_attempt_id": "trial", "final_retest_initiator": "agent",
        "binding_verified": True, "verdict": "PASS",
    }
    assert receipt_matches(auth, receipt, raw)
    assert not receipt_matches(auth, receipt, None)
    assert not receipt_matches(auth, receipt, raw + b" ")
    for field in receipt:
        assert not receipt_matches(auth, {**receipt, field: None}, raw)
    auth["authorization"]["inferrsi_revision"] = "c" * 40
    assert not receipt_matches(auth, receipt, raw)


@pytest.fixture
def snapshot():
    origin = {"full_name": REPO}
    done = {"status": "completed", "conclusion": "success", "head_sha": SHA, "name": JOB}
    return {
        "pulls/1": {
            "number": 1, "state": "open", "draft": True, "labels": [],
            "head": {"repo": origin, "sha": SHA, "ref": "codex/a2-pilot"},
            "base": {"repo": origin, "ref": "codex/a2-pilot-base"},
        },
        "actions/runs/2": {
            "event": "pull_request", "id": 2, "head_sha": SHA, "run_attempt": 3,
            "path": ".github/workflows/a2-pilot.yml", "head_repository": origin,
            "check_suite_id": 4,
        },
        "actions/runs/2/attempts/3/jobs": {"jobs": [
            {**done, "run_id": 2, "check_run_url": "https://example.org/check-runs/5"},
            {**done, "name": "unrelated publisher", "conclusion": "failure"},
        ]},
        "check-runs/5": {
            **done, "id": 5, "app": {"slug": "github-actions"}, "check_suite": {"id": 4},
            "pull_requests": [],
        },
    }


def read(data, expected=5):
    def get(path):
        return data[path.removeprefix(f"repos/{REPO}/")]

    return observe(REPO, 1, SHA, 2, 3, expected, get=get)[1]


def test_same_head_wait_resume_duplicate_and_revoke(snapshot, tmp_path):
    marker = tmp_path / "resume"
    check = snapshot["check-runs/5"]
    check.update(status="in_progress", conclusion=None)
    assert read(snapshot) == WAIT
    assert replay(read(snapshot), marker) == "HOLD"
    check.update(status="completed", conclusion="success")
    assert replay(read(snapshot), marker) == READY
    assert replay(read(snapshot), marker) == DUPLICATE
    check.update(conclusion="cancelled")
    assert replay(read(snapshot), marker) == "HOLD"


def test_mismatches_fail_closed(snapshot):
    for path, key, wrong in [
        ("pulls/1", "number", 9),
        ("pulls/1", "labels", [{"name": "bot:stop"}]),
        ("pulls/1", "state", "closed"),
        ("actions/runs/2", "head_repository", {"full_name": "sample/other"}),
        ("actions/runs/2", "run_attempt", 4),
        ("actions/runs/2", "path", "different-workflow"),
        ("check-runs/5", "app", {"slug": "impostor"}),
        ("check-runs/5", "head_sha", "c" * 40),
        ("check-runs/5", "check_suite", {"id": 7}),
    ]:
        changed = copy.deepcopy(snapshot)
        changed[path][key] = wrong
        with pytest.raises(ValueError):
            read(changed)
    with pytest.raises(ValueError):
        read(snapshot, expected=6)
    snapshot["pulls/1"]["head"]["sha"] = "c" * 40
    with pytest.raises(ValueError):
        read(snapshot)


def test_failed_job_blocks_even_with_successful_check(snapshot, tmp_path):
    job = snapshot["actions/runs/2/attempts/3/jobs"]["jobs"][0]
    job["conclusion"] = "failure"
    assert replay(read(snapshot), tmp_path / "resume") == "HOLD"


@pytest.mark.parametrize("guard", [
    {"voted": True}, {"invited": False}, {"stopped": True}, {"code_blocked": True},
])
def test_success_does_not_override_review_controls(guard, tmp_path):
    marker = tmp_path / "resume"
    assert replay(READY, marker, **guard) == "HOLD"
    assert not marker.exists()
