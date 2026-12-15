"""Fork-only CPU evidence and historical gate tests. No device required."""

import base64
import copy
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.repository.a2_cpu import measure, packet
from tests.repository.a2_pilot import RELEASE, RUN, decide, digest, reviewed, verify

ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 40
JOB = "11111111-1111-1111-1111-111111111111"


def test_only_the_a2_execution_step_notifies():
    command = [sys.executable, "-X", "utf8", ROOT / ".buildkite/upload_pipeline.py"]
    steps = yaml.safe_load(subprocess.check_output(command))["steps"][0]["steps"]
    assert [s["key"] for s in steps if "notify" in s] == ["qwen-image-agent-a2"]
    notify, = next(s["notify"] for s in steps if s["key"] == "qwen-image-agent-a2")
    assert notify["github_check"]["name"] == "inferrsi/a2-job"


@pytest.fixture(scope="module")
def cpu(tmp_path_factory):
    root = tmp_path_factory.mktemp("cpu")
    measure(root)
    return packet(root, SHA, JOB)


def test_native_report_and_measurements(cpu):
    before, after, receipt = verify(cpu, SHA, JOB)
    assert before > after and receipt["verdict"] == "PASS"
    for field in receipt:
        with pytest.raises(ValueError):
            verify({**cpu, "receipt": {**receipt, field: None}}, SHA, JOB)
    for field in ("campaign", "head", "job", "results"):
        with pytest.raises(ValueError):
            verify({**cpu, field: "" if field != "results" else {}}, SHA, JOB)
    key = "execution/measurement-001-candidate/result.json"
    with pytest.raises(ValueError, match="digest"):
        verify({**cpu, "results": {**cpu["results"], key: cpu["results"][key] + " "}}, SHA, JOB)


@pytest.mark.parametrize("bad", [
    "unbound", "delivery", "final", "score", "speedup", "quality", "mixed",
])
def test_even_with_rehashed_report(cpu, bad):
    data = copy.deepcopy(cpu)
    doc = json.loads(data["campaign"])
    if bad == "unbound":
        doc["final"]["binding"]["verified"] = False
    elif bad == "delivery":
        doc["acceptance"]["delivery_accepted"] = False
    elif bad == "final":
        doc["final"] = None
    elif bad == "score":
        doc["metrics"][-1]["candidate"] /= 2
    elif bad == "speedup":
        doc["metrics"][-1]["speedup"] *= 2
    elif bad == "quality":
        doc["checks"][-1]["observation"]["quality_passed"] = False
    else:
        doc["final"]["fingerprint"] = doc["baseline"]["fingerprint"]
    data["campaign"] = json.dumps(doc)
    data["receipt"]["campaign_result_sha256"] = digest(data["campaign"])
    with pytest.raises(ValueError):
        verify(data, SHA, JOB)


def test_late_receipt_and_stale_checks(cpu):
    encoded = base64.b64encode(gzip.compress(json.dumps(cpu).encode())).decode()
    url = "https://buildkite.com/dong1017/omnirsi-check-pilot/builds/"
    run = dict(id=1, head_sha=SHA, name=RUN, status="completed", conclusion="success",
               app={"id": 805657, "slug": "buildkite"}, pull_requests=[{"number": 10}],
               details_url=url + "1#" + JOB, output={"summary": digest(encoded)})
    release = dict(run, name=RELEASE, id=2, output={"text": encoded},
                   details_url=url + "1#" + JOB.replace("1", "2"))
    assert decide([run], SHA, 10) == "WAITING_EVIDENCE"
    assert decide([run, release], SHA, 10)[:2] == (1, 2)
    newer = dict(run, details_url=url + "2#" + JOB, status="in_progress")
    assert decide([run, release, newer], SHA, 10) == "WAITING_BUILD"
    assert decide([run, dict(release, details_url=url + "2#" + JOB)], SHA, 10) == "WAITING_BUILD"
    for bad in (dict(app={"slug": "buildkite", "id": 1}), dict(details_url=url + "1#" + JOB),
                dict(head_sha="b" * 40), dict(conclusion="failure"), dict(pull_requests=[]),
                dict(output={"text": encoded + "x"})):
        with pytest.raises(ValueError):
            decide([run, {**release, **bad}], SHA, 10)
    with pytest.raises(ValueError):
        decide([run, release, release], SHA, 10)


def test_only_success_for_this_revision_and_receipt_counts():
    job = dict(name="Review CPU evidence 42", head_sha=SHA, conclusion="success")
    history = dict(total_count=1, jobs=[job])
    assert reviewed(history, SHA, job["name"])
    assert not reviewed(history, "b" * 40, job["name"])
    assert not reviewed(history, SHA, "Review CPU evidence 43")
    for state in (None, "failure", "cancelled", "skipped"):
        job["conclusion"] = state
        assert not reviewed(history, SHA, job["name"])
    with pytest.raises(ValueError):
        reviewed(dict(total_count=2, jobs=[job]), SHA, job["name"])


def test_two_workloads_rounded_log_replay_only(monkeypatch):
    """Four changes can have mixed signs even when the best-metric gate passes."""
    monkeypatch.syspath_prepend(str(ROOT / "tests/e2e"))
    from omni_bench_trial import compare_metrics, performance_gate

    path = ROOT / "tests/e2e/task/qwen-image-21-turbo-agent.json"
    task = json.loads(path.read_bytes())["omni_bench"]
    cases = task["upstream_cases"]
    limit = task["performance_gate"]["max_regression_pct"]

    def metrics(ms, duration):
        return {"mean_e2el_ms": ms, "request_throughput": 20 / duration}

    rows = {k: compare_metrics(metrics(*b), metrics(*a), task["metrics"])
            for k, a, b in zip(cases, [(9136.58, 183.13), (11513.41, 230.69)],
                                [(9122.93, 182.89), (11545.68, 231.34)], strict=True)}
    assert performance_gate(rows, limit)["passed"]
    assert rows[cases[0]]["mean_e2el_ms"]["change_pct"] < 0
    assert rows[cases[1]]["request_throughput"]["change_pct"] < 0
    rows[cases[1]]["mean_e2el_ms"]["change_pct"] = 5.001
    assert not performance_gate(rows, limit)["passed"]
