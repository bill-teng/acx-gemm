"""Run the project's read-only checks and request at most one Codex correction."""

import json
import subprocess  # noqa: TID251 - Invoke the pinned Ruff and pytest executables.
import sys
from pathlib import Path
from typing import NamedTuple

CHECK_TIMEOUT = 15
OUTPUT_LIMIT = 2000


class CheckResult(NamedTuple):
    name: str
    status: int
    output: str


def run_checks(root: Path) -> list[CheckResult]:
    tools = root / ".venv" / "bin"
    ruff_flags = ["--no-cache", "--output-format", "concise", "."]
    checks = {
        "ruff check": [tools / "ruff", "check", "--no-fix", *ruff_flags],
        "ruff format": [tools / "ruff", "format", "--check", *ruff_flags],
        "pytest": [
            tools / "python",
            "-B",
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-q",
            "tests/test_dispatch.py",
            "tests/test_reference.py",
        ],
    }
    results = []
    for name, command in checks.items():
        try:
            proc = subprocess.run(
                command,
                check=False,
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                timeout=CHECK_TIMEOUT,
            )
            status, output = proc.returncode, proc.stdout.strip()
            if status and output.endswith("No module named pytest"):
                output = (
                    f"Setup error. Install from requirements.lock in .venv.\n{output}"
                )
            elif status not in (0, 1) or (status and not output):
                output = f"Check could not complete (exit {status}).\n{output}"
        except subprocess.TimeoutExpired:
            status, output = 124, f"Check timed out after {CHECK_TIMEOUT} seconds."
        except OSError as exc:
            status = 127
            output = f"Setup error. Check .venv and requirements.lock. {exc}"
        if len(output) > OUTPUT_LIMIT:
            output = output[:OUTPUT_LIMIT] + "\n[output truncated]"
        results.append(CheckResult(name, status, output))
    return results


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except ValueError as exc:
        print(f"Invalid Stop event. {exc}", file=sys.stderr)
        return 1
    if not isinstance(event, dict) or not isinstance(
        event.get("stop_hook_active", False), bool
    ):
        print("Expected a Stop event with a boolean stop_hook_active.", file=sys.stderr)
        return 1

    failures = [
        f"{check.name}:\n{check.output}"
        for check in run_checks(Path(__file__).resolve().parents[1])
        if check.status
    ]
    if not failures:
        return 0
    report = "\n\n".join(failures)
    if event.get("stop_hook_active"):
        print(json.dumps({"systemMessage": f"Checks still failing:\n{report}"}))
        return 0
    print("Fix the failing project checks and verify the result.", file=sys.stderr)
    print(report, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
