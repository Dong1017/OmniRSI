"""Read-only fork experiment. Observe one GitHub Actions CPU check, never cast a review."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

JOB = "A2 pilot CPU fixture"
WAIT = "WAITING_EVIDENCE"
READY = "READY_FOR_REVIEW"
DUPLICATE = "ALREADY_RESUMED"


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", path], timeout=20))


def observe(repo, number, sha, run, attempt, expected, *, get=api):
    """Bind to the event PR and exact job. Check Run.pull_requests may be empty."""
    root = f"repos/{repo}"
    pr = get(f"{root}/pulls/{number}")
    if not (
        pr["number"] == number and pr["state"] == "open" and pr["draft"]
        and pr["base"]["repo"]["full_name"] == repo == pr["head"]["repo"]["full_name"]
        and pr["base"]["ref"] == "codex/a2-pilot-base"
        and pr["head"]["ref"] == "codex/a2-pilot" and pr["head"]["sha"] == sha
        and not any(label["name"] == "bot:stop" for label in pr["labels"])
    ):
        raise ValueError("PR changed or stopped")
    path = f"{root}/actions/runs/{run}"
    current = get(path)
    if not (
        current["event"] == "pull_request" and current["head_sha"] == sha
        and current["id"] == run and current["run_attempt"] == attempt
        and current["path"] == ".github/workflows/a2-pilot.yml"
        and current["head_repository"]["full_name"] == repo
    ):
        raise ValueError("Wrong workflow, revision or attempt")
    jobs = get(f"{path}/attempts/{attempt}/jobs")["jobs"]
    job, = [item for item in jobs if item["name"] == JOB]
    check_id = int(job["check_run_url"].rsplit("/", 1)[1])
    check = get(f"{root}/check-runs/{check_id}")
    if not (
        (expected is None or check_id == expected)
        and check["id"] == check_id and check["name"] == JOB
        and check["app"]["slug"] == "github-actions"
        and check["head_sha"] == sha and check["check_suite"]["id"] == current["check_suite_id"]
        and job["run_id"] == run and job["head_sha"] == sha
    ):
        raise ValueError("Unexpected check source or revision")
    if check["status"] != "completed" or job["status"] != "completed":
        return check_id, WAIT
    if check["conclusion"] != "success" or job["conclusion"] != "success":
        return check_id, "JOB_NOT_SUCCESSFUL"
    return check_id, READY


def replay(state, marker, *, invited=True, voted=False, stopped=False, code_blocked=False):
    """One simulated invitation and an exclusive local marker, scoped to this replay."""
    if state != READY or not invited or voted or stopped or code_blocked:
        return "HOLD"
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        return DUPLICATE
    return READY


def main(phase):
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repo = os.environ["GITHUB_REPOSITORY"]
    sha = event["pull_request"]["head"]["sha"]
    number = event["number"]
    run = int(os.environ["GITHUB_RUN_ID"])
    attempt = int(os.environ["GITHUB_RUN_ATTEMPT"])
    expected = None if phase == "waiting" else int(os.environ["EXPECTED_CHECK"])
    target = repo, number, sha, run, attempt, expected
    for retry in range(6):
        check_id, state = observe(*target)
        if phase == "waiting" or state != WAIT:
            break
        time.sleep(2)
    if phase == "waiting":
        if state != WAIT:
            raise RuntimeError("Expected a running CPU check")
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            print(f"check={check_id}", file=out)
        result = WAIT
    else:
        key = f"review-{event['repository']['id']}-{number}-{sha}"
        marker = Path(os.environ["RUNNER_TEMP"]) / key
        first = replay(state, marker)
        _, fresh = observe(*target)
        second = replay(fresh, marker)
        result = f"{WAIT} → {first} → {second}"
    summary = (
        f"### {result}\n\nDraft PR #{number} · \x60{sha}\x60 · attempt {attempt} · "
        f"[CPU check {check_id}](https://github.com/{repo}/runs/{check_id})\n\n"
        "GitHub-only simulation. No Buildkite result, device validation or review vote."
    )
    print(summary)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
        print(summary, file=out)
    if phase != "waiting" and (first, second) != (READY, DUPLICATE):
        raise RuntimeError(f"Replay held or mismatched ({state}, {fresh})")


if __name__ == "__main__":
    main(sys.argv[1])
