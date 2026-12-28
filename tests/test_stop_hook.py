import pytest

from tools import stop_hook

AGY_DONE = {"terminationReason": "NO_TOOL_CALL", "lastUserInput": "fix it"}


@pytest.mark.parametrize(
    "agent,event,decision",
    [
        ("codex", {"permission_mode": "default"}, "block"),
        ("claude", {"permission_mode": "acceptEdits"}, "block"),
        ("agy", AGY_DONE, "continue"),
    ],
)
def test_failure_keeps_agent_going(agent, event, decision):
    result = stop_hook.respond(agent, event, check=lambda: "E501 too long")
    assert result["decision"] == decision
    assert "E501 too long" in result["reason"]
    assert stop_hook.respond(agent, event, check=lambda: None) == {}


@pytest.mark.parametrize(
    "agent,event",
    [
        ("codex", {"permission_mode": "plan"}),
        ("claude", {"permission_mode": "plan"}),
        ("agy", AGY_DONE | {"lastUserInput": "/plan review it"}),
        ("agy", AGY_DONE | {"terminationReason": "USER_CANCELED"}),
    ],
)
def test_checks_skipped_when_agent_cannot_fix(agent, event):
    def check():
        pytest.fail("checks should not run")

    assert stop_hook.respond(agent, event, check=check) == {}


def test_missing_tox_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(stop_hook, "CHECKS", [str(tmp_path / "tox")])
    assert "One-time setup" in stop_hook.run_checks()
