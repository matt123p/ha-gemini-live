"""Build a versioned prerelease from main without changing the stable branch."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

COMPONENT = Path("custom_components/gemini_live")
MANIFEST = COMPONENT / "manifest.json"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def gh(*args: str, notes: str | None = None) -> str:
    return subprocess.check_output(["gh", *args], input=notes, text=True).strip()


def candidate(stable: str, releases: list[str]) -> tuple[str, str]:
    """Find the next unused beta tag and the main revision to compare against."""
    match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", stable)
    if not match:
        raise ValueError(f"Unexpected stable release {stable!r}")
    major, minor, patch = map(int, match.groups())
    prefix = f"v{major}.{minor}.{patch + 1}b"
    pattern = re.compile(re.escape(prefix) + r"(\d+)")
    published = {int(m[1]): tag for tag in releases if (m := pattern.fullmatch(tag))}
    # Each beta commit has one parent, the exact main commit it packaged.
    base = published[max(published)] + "^" if published else stable
    git("merge-base", "--is-ancestor", base, "HEAD")
    # A failed release upload can leave an unpublished tag. Never overwrite it
    # or use it as evidence that users have already received the changes.
    tags = git("tag", "--list", prefix + "*").splitlines()
    used = [int(m[1]) for tag in tags if (m := pattern.fullmatch(tag))]
    return f"{prefix}{max(used, default=0) + 1}", base


def release_notes(tag: str, base: str, source: str) -> str:
    """Report changes to the installed integration since the last published build."""
    repo = f"https://github.com/{os.environ['GITHUB_REPOSITORY']}"
    previous = git("rev-parse", base + "^{commit}")
    changes = git(
        "log",
        "--no-merges",
        "--format=- %s (%h)",
        f"{previous}..{source}",
        "--",
        str(COMPONENT),
    )
    return (
        f"**Gemini Live {tag}** is a testing build of "
        f"[main at {source[:8]}]({repo}/commit/{source}). "
        "Restart Home Assistant after updating.\n\n"
        f"## Integration changes\n\n{changes or 'See the comparison below.'}\n\n"
        f"[Compare source changes]({repo}/compare/{previous}...{source})\n"
    )


def run(*, preview: bool = False, publish: str | None = None) -> None:
    """Plan and test in a read-only job, then recheck in a clean publishing job."""
    source = git("rev-parse", "HEAD")
    stable = gh("release", "view", "--json", "tagName", "--jq", ".tagName")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if stable != "v" + manifest["version"]:
        raise RuntimeError("The version on main must match the latest stable release")
    releases = gh(
        "api",
        "--paginate",
        "repos/{owner}/{repo}/releases",
        "--jq",
        ".[] | select(.prerelease and (.draft | not)) | .tag_name",
    )
    tag, base = candidate(stable, releases.splitlines())
    if publish and (
        publish != tag
        or git("ls-remote", "origin", "refs/heads/main").split()[0] != source
    ):
        raise RuntimeError(
            "The release or main changed during validation. Rerun the build."
        )
    if not preview and not git(
        "diff", "--name-only", base, source, "--", str(COMPONENT)
    ):
        print("No integration changes since the last published build.")
        return

    manifest["version"] = tag[1:]
    MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    notes = release_notes(tag, base, source)
    if not publish:
        print(notes)
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print(f"tag={tag}", file=output)
        return

    # Only the tag points at this version-only commit. Keep main on stable.
    git("switch", "--detach", source)
    git(
        "-c",
        "user.name=github-actions[bot]",
        "-c",
        "user.email=41898282+github-actions[bot]@users.noreply.github.com",
        "commit",
        "--only",
        "-m",
        f"Package {tag} from {source[:8]}",
        "--",
        str(MANIFEST),
    )
    git("push", "origin", f"HEAD:refs/tags/{tag}")
    print(
        gh(
            "release",
            "create",
            tag,
            "--verify-tag",
            "--prerelease",
            "--latest=false",
            "--title",
            f"{tag} - Gemini Live nightly beta",
            "--notes-file",
            "-",
            notes=notes,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--publish", metavar="TESTED_TAG")
    run(**vars(parser.parse_args()))
