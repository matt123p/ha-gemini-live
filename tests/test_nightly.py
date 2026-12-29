"""Exercise the beta publisher with real, disposable Git repositories."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import nightly
from scripts.nightly import COMPONENT, MANIFEST, git


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/voice")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    git("init", "--bare", "remote.git")
    git("remote", "add", "origin", str(tmp_path / "remote.git"))
    COMPONENT.mkdir(parents=True)
    MANIFEST.write_text('{"version": "1.0.15"}\n')
    git("add", str(MANIFEST))
    git("commit", "-m", "Stable")
    git("tag", "-a", "v1.0.15", "-m", "Release")
    git("push", "origin", "main", "--tags")
    server = SimpleNamespace(stable="v1.0.15", betas=[], releases=[])

    def gh(*args, notes=None):
        if args[:2] == ("release", "view"):
            return server.stable
        if args[0] == "api":
            return "\n".join(server.betas)
        assert args[:2] == ("release", "create")
        assert {"--verify-tag", "--prerelease", "--latest=false"} <= set(args)
        server.betas.append(args[2])
        server.releases.append(notes)
        return "release-url"

    monkeypatch.setattr(nightly, "gh", gh)
    return server


def change(message):
    path = COMPONENT / "voice.py"
    path.write_text(message)
    git("add", str(path))
    git("commit", "-m", message)
    git("push", "origin", "main")
    return git("rev-parse", "HEAD")


def test_docs_only_and_preview_never_publish(repo):
    Path("README.md").write_text("Documentation")
    git("add", "README.md")
    git("commit", "-m", "Docs")
    nightly.run()
    assert not Path("output").exists()
    nightly.run(preview=True)
    assert Path("output").read_text().strip() == "tag=v1.0.16b1"
    assert json.loads(MANIFEST.read_text())["version"] == "1.0.16b1"
    assert not repo.releases
    assert git("tag") == repo.stable


def test_publish_only_changed_code_and_keep_stable_on_main(repo):
    source = change("First change")
    nightly.run(publish="v1.0.16b1")
    assert git("ls-remote", "origin", "refs/heads/main").split()[0] == source
    assert git("ls-remote", "origin", "refs/tags/v1.0.16b1").split()[0] == git(
        "rev-parse", "HEAD"
    )
    assert git("rev-parse", "HEAD^") == source
    assert git("diff", "--name-only", "main", "HEAD") == MANIFEST.as_posix()
    assert json.loads(MANIFEST.read_text())["version"] == "1.0.16b1"
    assert "First change" in repo.releases[0]

    git("switch", "main")
    git("fetch", "--tags", "origin")
    assert json.loads(MANIFEST.read_text())["version"] == "1.0.15"
    nightly.run()
    assert not Path("output").exists()
    change("Second change")
    nightly.run(publish="v1.0.16b2")
    assert "Second change" in repo.releases[1]
    assert "First change" not in repo.releases[1]


def test_version_rollover_and_unpublished_tags(repo):
    git("tag", "v1.0.16b9")
    git("tag", "v1.0.16b10")
    assert nightly.candidate(repo.stable, []) == ("v1.0.16b11", "v1.0.15")
    git("tag", "v1.0.16")
    assert nightly.candidate("v1.0.16", ["v1.0.16b9"]) == ("v1.0.17b1", "v1.0.16")


def test_reject_stale_candidate(repo):
    source = change("Candidate")
    change("Newer main")
    git("switch", "--detach", source)
    with pytest.raises(RuntimeError, match="changed during validation"):
        nightly.run(publish="v1.0.16b1")
    git("switch", "main")
    git("tag", "v1.0.16b1")
    with pytest.raises(RuntimeError, match="changed during validation"):
        nightly.run(publish="v1.0.16b1")
    repo.stable = "v1.0.16"
    with pytest.raises(RuntimeError, match="latest stable release"):
        nightly.run()
    assert not repo.releases
