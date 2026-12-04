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


def test_the_handoff_is_exercised_on_pull_requests() -> None:
    """The publish path only runs on main and tags, so a broken artifact
    handoff would surface on a release push; `verify` loads the same tarball
    on pull requests (#1420)."""
    jobs = _workflow()["jobs"]
    assert jobs["verify"]["if"] == "github.event_name == 'pull_request'"
    assert jobs["verify"]["needs"] == "build"
    assert jobs["publish"]["needs"] == "build"


def test_the_image_is_built_once_and_handed_off() -> None:
    jobs = _workflow()["jobs"]
    build_push = [
        step for step in jobs["build"]["steps"]
        if "docker/build-push-action" in str(step.get("uses"))
    ]
    assert len(build_push) == 1
    assert build_push[0]["with"]["push"] is False
    assert build_push[0]["with"]["outputs"] == "type=docker,dest=/tmp/image.tar"
    assert jobs["build"]["outputs"]["tags"] == "${{ steps.meta.outputs.tags }}"
    publish_builds = [
        step for step in jobs["publish"]["steps"]
        if "build-push" in str(step.get("uses"))
    ]
    assert publish_builds == [], "publish must push the built tarball, not rebuild"


def test_verify_fails_when_the_tag_list_is_empty() -> None:
    """The two guards are separate jobs, so one assertion does not cover both:
    each is pinned against its own step (#1424)."""
    jobs = _workflow()["jobs"]
    show_steps = [
        step for step in jobs["verify"]["steps"]
        if step.get("name") == "Show the tags it would push"
    ]
    assert len(show_steps) == 1
    assert 'test -n "$TAGS"' in show_steps[0]["run"]


def test_publish_fails_when_the_tag_list_is_empty() -> None:
    """`verify` guards the empty tag list on PRs; `publish` runs only off them,
    so it needs its own guard or it exits green having pushed nothing."""
    jobs = _workflow()["jobs"]
    push_steps = [s for s in jobs["publish"]["steps"] if s.get("name") == "Push every tag"]
    assert len(push_steps) == 1
    assert 'test -n "$TAGS"' in push_steps[0]["run"]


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
