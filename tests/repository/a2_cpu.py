"""One tiny CPU optimization with real measurements, quality checks and independent final."""
import base64
import gzip
import hashlib
import json
import os
import runpy
import shutil
import sys
import tempfile
import timeit
from pathlib import Path


def trial(source, output):
    fn = runpy.run_path(str(source / "engine.py"))["compute"]
    correct = all(fn(n) == sum(i*i for i in range(n)) for n in (0, 1, 91, 10000))
    elapsed = timeit.timeit(lambda: fn(10000), number=50)
    output.write_text(json.dumps({"seconds": elapsed, "correct": correct, "dataset": "squares-v1"}))


def measure(root):
    from inferrsi.apps.delivery import export_bundle
    from inferrsi.harness.manager import (
        DiagnoseSession,
        EvaluateSessionRound,
        FinalizeSession,
    )
    from tests.fixtures.target_review import calibrated_request
    from tests.repository.check_external_service_example import operation

    project, session, protocol = root / "project", root / "session", root / "protocol"
    project.mkdir(parents=True)
    protocol.mkdir()
    shutil.copyfile(__file__, protocol / "cpu.py")
    task = root / "task.md"
    task.write_text("Measure 50 calls to sum squares of range(10000), preserving exact outputs.")
    engine = project / "engine.py"
    engine.write_text("def compute(n): return sum(i*i for i in range(n))\n")
    command = '"{python}" "{protocol}/cpu.py" "{candidate}" "{result}"'
    operation(calibrated_request(
        session=session, repo=project, include=["engine.py"], protocol=protocol,
        instructions=task,
        measure_command=command, quality_command=command, metric_key="seconds", metric_unit="s",
        direction="minimize", quality_key="correct", quality_benchmark="squares-v1",
        scope="CPU server compute", comparison="abba", repetitions=2, warmups=1,
        min_improvement_pct=1, rounds=2, max_minutes=3, evaluation_timeout_seconds=30,
        final_reserve_seconds=15, knowledge="off", condition="CPU example integration only",
    ))
    note = root / "observed.txt"
    note.write_text("Each call enumerates 10000 integers. Replace the loop.")
    operation(DiagnoseSession(session=session, bottleneck="integer loop", evidence=note))
    engine.write_text("def compute(n): return (n-1)*n*(2*n-1)//6\n")
    operation(EvaluateSessionRound(
        session=session, candidate=project, hypothesis="Use the exact closed form",
    ))
    operation(FinalizeSession(session=session, reason="CPU example complete"))
    export_bundle(session, root / "export")


def packet(root, sha, job):
    # Only the disposable, fixed CPU task. Never export arbitrary campaign data to Checks.
    raw = (root / "export/campaign-result.json").read_bytes()
    report = json.loads(raw)
    final = report["final"]
    attempt = final["attempt_id"]
    folder = root / "session/final" / attempt
    return {
        "head": sha, "job": job, "campaign": raw.decode(),
        "results": {
            p.relative_to(folder).as_posix(): p.read_bytes().decode()
            for p in folder.glob("execution/*/result.json")
        },
        "receipt": {
            "campaign_result_sha256": hashlib.sha256(raw).hexdigest(),
            "baseline_revision": report["baseline"]["fingerprint"],
            "final_attempt_id": attempt, "final_retest_initiator": "cpu_fixture",
            "binding_verified": final["binding"]["verified"],
            "verdict": report["acceptance"]["verdict"],
        },
    }


if __name__ == "__main__":
    if len(sys.argv) == 3:
        trial(*map(Path, sys.argv[1:]))
    else:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="pilot-") as work:
            root = Path(work)
            measure(root)
            data = packet(root, os.environ["BUILDKITE_COMMIT"], os.environ["BUILDKITE_JOB_ID"])
            encoded = base64.b64encode(gzip.compress(json.dumps(data).encode()))
            Path("cpu-proof.b64").write_bytes(encoded)
