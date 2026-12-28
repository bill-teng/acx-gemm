"""Stop hook shared by Codex, Claude Code, and Antigravity (agy).

Usage: stop_hook.py {codex,claude,agy} < event.json

Runs the repository checks and asks the agent for another pass if any fail.
The result is JSON on stdout with exit code 0, the only form all three accept:
agy ignores hooks that exit nonzero. Runs under the system Python so that a
missing .venv is reported to the agent instead of silently skipping the checks.
"""

import json

# Runs the project's tox, which lives in .venv and not in this interpreter.
import subprocess  # noqa: TID251
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKS = [
    str(ROOT / ".venv/bin/tox"),
    *("run-parallel", "-q", "--parallel-no-spinner", "-e", "check,aislop"),
]
# The decision each agent reads as "do not stop yet".
KEEP_GOING = {"codex": "block", "claude": "block", "agy": "continue"}


def can_fix(agent, event):
    """Return whether the agent could act on a failure if it kept going."""
    if agent == "agy":
        # agy also fires Stop on cancellation and errors, and it exposes plan
        # mode only as a prefix on the user's message.
        return event.get("terminationReason") == "NO_TOOL_CALL" and not event.get(
            "lastUserInput", ""
        ).startswith("/plan")
    return event.get("permission_mode") != "plan"


def run_checks():
    """Return the output of the failed checks, or None if they all passed."""
    try:
        result = subprocess.run(
            CHECKS,
            check=False,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError as error:
        return f"Could not run tox: {error}. See 'One-time setup' in README.md."
    return result.stdout if result.returncode else None


def respond(agent, event, check=run_checks):
    """Return the hook result to print for this agent."""
    failure = check() if can_fix(agent, event) else None
    if failure is None:
        return {}
    return {
        "decision": KEEP_GOING[agent],
        "reason": f"Repository checks failed. Fix them before stopping.\n\n{failure}",
    }


if __name__ == "__main__":
    print(json.dumps(respond(sys.argv[1], json.load(sys.stdin))))
