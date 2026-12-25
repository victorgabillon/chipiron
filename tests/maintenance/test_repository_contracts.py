"""Safety contracts for validation and release publication workflows."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_dependabot_separates_security_and_scientific_maintenance() -> None:
    """Routine grouping covers manifests without delaying security or hiding science."""
    config = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text())
    updates = {(u["package-ecosystem"], u["directory"]): u for u in config["updates"]}
    assert set(updates) == {("pip", "/"), ("github-actions", "/")}
    for update in updates.values():
        assert update["schedule"]["interval"] == "monthly"
        assert not {"ignore", "cooldown"} & update.keys()
        groups = update["groups"]
        assert all(g["applies-to"] == "version-updates" for g in groups.values())
        routine = [g for g in groups.values() if g["applies-to"] == "version-updates"]
        assert routine[-1]["patterns"] == ["*"]
    assert updates["pip", "/"]["versioning-strategy"] == "increase"
    assert updates["pip", "/"]["exclude-paths"] == [".github/ci-cpu-constraints.txt"]
    scientific = updates["pip", "/"]["groups"]["scientific-runtime"]["patterns"]
    assert {"algorhino-coral", "algorhino-anemone", "torch*"} <= set(scientific)
    actions = updates["github-actions", "/"]["groups"]["artifact-actions"]
    assert set(actions["patterns"]) == {
        "actions/upload-artifact",
        "actions/download-artifact",
    }


def test_pr_validation_has_no_publication_credentials_or_push() -> None:
    """PR and main-branch validation cannot authenticate or publish images."""
    text = (ROOT / ".github/workflows/ci.yaml").read_text()
    workflow = yaml.load(text, Loader=yaml.BaseLoader)
    assert "pull_request" in workflow["on"]
    assert workflow["on"]["push"]["branches"] == ["main"]
    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets." not in text
    assert "docker/login-action" not in text
    assert "docker push" not in text
    assert "push: true" not in text
    assert "python -m tox" in text


def test_publication_requires_explicit_dispatch_and_qualified_artifacts() -> None:
    """A tag alone cannot publish; source/coverage/artifacts precede credentials."""
    workflow = yaml.load(
        (ROOT / ".github/workflows/release.yml").read_text(), Loader=yaml.BaseLoader
    )
    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert (
        workflow["on"]["workflow_dispatch"]["inputs"]["qualification_run_id"][
            "required"
        ]
        == "true"
    )
    assert set(workflow["jobs"]) == {"verify", "publish"}
    job = workflow["jobs"]["verify"]
    assert "refs/tags/v" in job["if"]
    assert "victorgabillon/chipiron" in job["if"]
    steps = job["steps"]
    operations = [
        s["run"]
        for s in steps
        if s.get("run", "").startswith("python -m scripts.ci_release")
    ]
    assert operations == [
        "python -m scripts.ci_release source",
        "python -m scripts.ci_release qualification",
        "python -m scripts.ci_release distributions",
    ]
    assert job["permissions"] == {"contents": "read", "actions": "read"}
    publish = workflow["jobs"]["publish"]
    assert publish["needs"] == ["verify"]
    assert publish["environment"]["name"] == "pypi"
    assert publish["permissions"] == {"id-token": "write", "contents": "read"}
    assert publish["steps"][-2]["run"] == "python -m scripts.ci_release publish"
    assert publish["steps"][-1]["with"]["packages-dir"] == ".release-output/dist/"
    text = (ROOT / ".github/workflows/release.yml").read_text()
    assert "docker/login-action" not in text and "docker push" not in text
    assert "docker/build-push-action" not in text and "DOCKERHUB_" not in text
    assert "python -m build" not in text and "pip install -U" not in text
