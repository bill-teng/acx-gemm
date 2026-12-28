"""Exercise the project Stop hook in a disposable checkout."""

import json
import shutil
import subprocess  # noqa: TID251 - Run the actual Git and Codex shell commands.
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTINUE_TURN = 2


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "GEMM project"
    subprocess.run(["git", "init", "-q", root], check=True)
    (root / ".codex").mkdir()
    for name in ("hooks.json", "stop.sh"):
        shutil.copy(ROOT / ".codex" / name, root / ".codex")
    (root / "tests").mkdir()
    (root / ".venv").symlink_to(ROOT / ".venv", target_is_directory=True)
    shutil.copy(ROOT / "pyproject.toml", root)
    shutil.copy(ROOT / "check", root)
    (root / "tests/test_example.py").write_text("def test_ok():\n    assert True\n")
    return root


def stop(root, active=False):
    config = json.loads((root / ".codex/hooks.json").read_text())
    (group,) = config["hooks"]["Stop"]
    (hook,) = group["hooks"]
    return subprocess.run(
        ["sh", "-c", hook["command"]],
        cwd=root / "tests",
        check=False,
        input=json.dumps({"hook_event_name": "Stop", "stop_hook_active": active}),
        text=True,
        capture_output=True,
        timeout=hook["timeout"],
    )


def test_clean_stop(checkout):
    (checkout / "build-probe").mkdir()
    (checkout / "build-probe/generated.py").write_text("invalid syntax!")
    (checkout / "sim").mkdir()
    (checkout / "sim/test_sim.py").write_text(
        "def test_needs_rtl():\n    assert False\n"
    )
    for active in (False, True):
        result = stop(checkout, active)
        assert result.returncode == 0, result.stderr
        assert result.stdout == result.stderr == ""
    assert not (checkout / "uv.lock").exists()


@pytest.mark.parametrize(
    "source, issue",
    [
        ("def test_size():\n    assert len([]) != 37\n", "PLR2004"),
        ("def test_spacing():\n    assert 1==1\n", "unformatted"),
        ("def test_bad():\n    assert False\n", "test_bad"),
    ],
)
def test_each_check_can_request_a_correction(checkout, source, issue):
    (checkout / "tests/test_other.py").write_text(source)
    result = stop(checkout)
    assert result.returncode == CONTINUE_TURN
    assert issue in result.stderr


def test_combined_failures_allow_only_one_retry(checkout):
    source = checkout / "new.py"
    original = 'import subprocess\n\nsubprocess.run("date",shell=True)\n'
    source.write_text(original)
    (checkout / "tests/test_other.py").write_text("def test_bad():\n    assert False\n")
    first = stop(checkout)
    assert first.returncode == CONTINUE_TURN
    assert first.stdout == ""
    for issue in ("TID251", "S602", "unformatted", "test_bad"):
        assert issue in first.stderr
    retry = stop(checkout, active=True)
    assert retry.returncode == 0
    assert "test_bad" in json.loads(retry.stdout)["systemMessage"]
    assert source.read_text() == original


def test_missing_tools(checkout):
    (checkout / ".venv").unlink()
    result = stop(checkout)
    assert result.returncode == CONTINUE_TURN
    assert ".venv" in result.stderr
