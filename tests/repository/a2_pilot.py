"""Read-only fork pilot. A successful Buildkite job cannot release a review by itself."""

import base64
import gzip
import hashlib
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

RUN, RELEASE = "pilot/cpu-run", "pilot/cpu-receipt"
JOB = re.compile(r"https://buildkite.com/dong1017/omnirsi-check-pilot/builds/([1-9]\d*)#([a-f0-9-]{36})")
SIDES = ("baseline", "candidate")
STEPS = ("quality", "warmup-001", "measurement-001", "measurement-002")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def verify(data, sha, job):
    """Use only the native report and the exact final files. No search or warmup scores."""
    r, raw, files = data["receipt"], data["campaign"], data["results"]
    require(data["head"] == sha and data["job"] == job, "wrong execution")
    require(digest(raw) == r["campaign_result_sha256"], "campaign digest")
    report = json.loads(raw)
    b, c, f = (report[k] for k in ("baseline", "selected_candidate", "final"))
    a = report["acceptance"]
    require(f and f["status"] == "completed" and f["attempt_id"] == r["final_attempt_id"]
            and f["assessment_ref"] == a["assessment_ref"]
            == f"source:final/{f['attempt_id']}/observation.json"
            and a["assessment_provenance"]["verification"] == "verified"
            and r["final_retest_initiator"] == "cpu_fixture", "wrong final")
    require(b["verified"] is c["verified"] is r["binding_verified"] is f["binding"]["verified"]
            is True and r["baseline_revision"] == b["fingerprint"] != c["fingerprint"]
            == f["fingerprint"] == c["sha256"] and c["kind"] == "candidate", "binding")
    require(a["delivery_accepted"] is True and a["verdict"] == r["verdict"] == "PASS"
            and report["completion"]["status"] == "completed", "delivery")
    check, = [x for x in report["checks"] if x["phase"] == "final"
              and x["name"] == "frozen_assessment"]
    m, = [x for x in report["metrics"] if x["phase"] == "final"]
    obs = check["observation"]
    require(check["verdict"] == obs["verdict"] == "PASS" and obs["quality_passed"] is True
            and obs["eligible"] is True and m["sample_counts"] == dict.fromkeys(SIDES, 2)
            and m["comparability"]["comparable"] is True
            and m["evidence_refs"] == [a["assessment_ref"]]
            and (m["name"], m["unit"], m["direction"], m["statistic"], m["repetitions"])
            == ("seconds", "s", "minimize", "median", 2), "quality or metric")
    expected = {f"execution/{s}-{side}/result.json" for side in SIDES for s in STEPS}
    require(files.keys() == expected and obs["evidence_files"]
            == {k: digest(v) for k, v in files.items()}, "final file set or digest")
    for side in SIDES:
        rows = [json.loads(files[f"execution/{s}-{side}/result.json"]) for s in STEPS]
        require(all(x["correct"] is True and x["dataset"] == "squares-v1"
                    and type(x["seconds"]) in (int, float) and 0 < x["seconds"] < math.inf
                    for x in rows), "invalid sample")
        times = [x["seconds"] for x in rows[2:]]
        require(times == obs["metrics"]["samples"][side]
                and statistics.median(times) == m[side], "measurement mismatch")
    before, after = m["baseline"], m["candidate"]
    require(before == obs["baseline_score"] and after == obs["score"]
            and all(math.isclose(x["improvement_pct"], 100 * (1 - after / before))
                    and math.isclose(x["speedup"], before / after) for x in (m, obs)), "score")
    require(after <= before * .99, "CPU target missed")
    return before, after, r


def decide(checks, sha, number):
    builds = {}
    for c in checks:
        if c["name"] not in (RUN, RELEASE):
            continue
        match = JOB.fullmatch(c["details_url"] or "")
        require(match and c["app"]["id"] == 805657 and c["app"]["slug"] == "buildkite"
                and c["head_sha"] == sha and any(p["number"] == number for p in c["pull_requests"]),
                "unexpected source")
        builds.setdefault(int(match[1]), []).append((c, match[2]))
    if not builds:
        return "WAITING_BUILD"
    latest = builds[max(builds)]
    require(len({c["name"] for c, _ in latest}) == len(latest), "ambiguous retry")
    done = {}
    for c, job in latest:
        if c["status"] == "completed":
            require(c["conclusion"] == "success", "failed step")
            done[c["name"]] = (c, job)
    if RUN not in done:
        return "WAITING_BUILD"
    if RELEASE not in done:
        return "WAITING_EVIDENCE"
    run, job = done[RUN]
    release, publisher = done[RELEASE]
    encoded = release["output"]["text"] or ""
    require(job != publisher and digest(encoded) == run["output"]["summary"], "receipt digest")
    with gzip.GzipFile(fileobj=io.BytesIO(base64.b64decode(encoded, validate=True))) as stream:
        raw = stream.read(100001)
    require(len(raw) <= 100000, "oversized CPU packet")
    before, after, receipt = verify(json.loads(raw), sha, job)
    return run["id"], release["id"], before, after, receipt


def api(path):
    return json.loads(subprocess.check_output(
        ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"], timeout=20))


def read(sha, n):
    page = api(f"commits/{sha}/check-runs?filter=all&per_page=100")
    require(len(page["check_runs"]) == page["total_count"], "incomplete history")
    return decide(page["check_runs"], sha, n)


def reviewed(history, sha, key):
    # Artifacts can disappear on re-run. Look across attempts of this invitation.
    require(len(history["jobs"]) == history["total_count"], "incomplete review history")
    return any(j["name"] == key and j["head_sha"] == sha and j["conclusion"] == "success"
               for j in history["jobs"])


def main(phase):
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    pr, n, repo = event["pull_request"], event["number"], os.environ["GITHUB_REPOSITORY"]
    sha = pr["head"]["sha"]
    previous = None
    for _ in range(90):
        result = read(sha, n)
        if not isinstance(result, str):
            break
        require(phase == "watch", "evidence changed")
        if previous != result:
            print(result, sha, flush=True)
            previous = result
        time.sleep(8)
    else:
        raise TimeoutError("Evidence pending. Re-run this workflow on the same SHA.")
    run, release, before, after, receipt = result
    key = f"Review CPU evidence {release}"
    current = api(f"pulls/{n}")
    require(current["state"] == "open" and current["draft"]
            and current["head"]["repo"]["full_name"] == repo == current["base"]["repo"]["full_name"]
            and current["head"]["sha"] == sha and current["base"]["sha"] == pr["base"]["sha"]
            and current["head"]["ref"] == "codex/a2-pilot"
            and current["base"]["ref"] == "codex/a2-pilot-base"
            and not current["labels"] and not current["comments"] and not current["review_comments"]
            and not api(f"pulls/{n}/reviews"), "draft moved, stopped or reviewed")
    issue = api("issues/9")
    require(n == 10 and issue["state"] == "open" and not issue["labels"]
            and not issue["comments"], "pilot stopped")
    history = api(f"actions/runs/{os.environ['GITHUB_RUN_ID']}/jobs?filter=all&per_page=100")
    state = "ALREADY_RESUMED" if reviewed(history, sha, key) else "READY_FOR_REVIEW"
    if phase == "watch":
        print(state, sha, release, flush=True)
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            if state == "READY_FOR_REVIEW":
                print(f"key={key}", file=out)
        return
    require(state == "READY_FOR_REVIEW" and key == os.environ["EXPECTED_KEY"], "stale invitation")
    report = (
        f"### CPU evidence review · PR #{n}\n\nHead \x60{sha}\x60 · "
        f"[run](https://github.com/{repo}/runs/{run}) · "
        f"[receipt](https://github.com/{repo}/runs/{release})\n\n"
        f"Verified campaign \x60{receipt['campaign_result_sha256']}\x60 and eight files for "
        f"\x60{receipt['final_attempt_id']}\x60. Final fingerprint matches the selection. "
        "Both quality checks passed.\n\n"
        f"Median of two measurements per side, 50 calls each, excluding warmup. "
        f"Loop {before:.9g} s → formula {after:.9g} s ({100*(after/before-1):+.3f}%). "
        "The 1% CPU target passed. Fixture-initiated retest with test calibration. "
        "No device or agent claim, code approval or merge."
    )
    print(report)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
        print(report, file=out)


if __name__ == "__main__":
    main(sys.argv[1])
