"""Documented public commands must start."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "histodae", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )


def test_documented_help_commands_start():
    commands = [
        ["--help"],
        ["train", "--help"],
        ["pipeline", "--help"],
        ["extract", "--help"],
        ["cluster", "--help"],
        ["zoo", "--help"],
        ["run", "--help"],
        ["baselines", "--help"],
        ["transfer", "--help"],
        ["external", "--help"],
        ["external", "list"],
        ["data", "--help"],
        ["data", "list"],
        ["data", "hepar", "--help"],
        ["data", "pannuke", "--help"],
        ["baselines", "list"],
        ["baselines", "smoke", "--model", "simclr"],
        ["baselines", "smoke", "--model", "frozen_resnet50"],
        ["transfer"],
        ["zoo", "list"],
    ]
    for args in commands:
        proc = _run(args)
        assert proc.returncode == 0, f"{args} failed:\n{proc.stderr}\n{proc.stdout}"
        assert proc.stdout.strip() or proc.stderr.strip()
