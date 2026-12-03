"""The image workflow's permission and concurrency shape (#983, #1420).

Both are invariants a later tidy-up could silently undo: the publish job's PR
gate is the only thing keeping ``packages: write`` off pull-request runs, and
the per-commit concurrency group is what stops a third push from replacing a
pending main run and losing that commit's ``sha-<commit>`` tag.
"""

from __future__ import annotations

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/image.yml"


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def test_only_the_publish_job_holds_packages_write() -> None:
    jobs = _workflow()["jobs"]
    assert jobs["publish"]["permissions"]["packages"] == "write"
    assert "packages" not in jobs["build"]["permissions"]


def test_the_publish_job_is_gated_off_pull_requests() -> None:
    """Delete this gate and PR runs silently regain packages: write."""
    jobs = _workflow()["jobs"]
    assert jobs["publish"]["if"] == "github.event_name != 'pull_request'"
    assert jobs["publish"]["needs"] == "build"


def test_publish_serialises_per_ref() -> None:
    """Per-commit groups on the workflow leave two publishes free to race on
    ``latest``; the publish job's own group is what orders them (#1421)."""
    publish = _workflow()["jobs"]["publish"]["concurrency"]
    assert publish["group"] == "image-publish-${{ github.ref }}"
    assert publish["cancel-in-progress"] is False


def test_push_runs_get_a_concurrency_group_per_commit() -> None:
    """A shared group allows one running plus one pending run, so a third push
    replaced a pending main run and dropped its tag (#1420)."""
    concurrency = _workflow()["concurrency"]
    assert concurrency["group"] == (
        "image-${{ github.ref }}-${{ github.event_name == 'push' && github.sha || 'pr' }}"
    )
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
