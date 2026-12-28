"""Command-line options for the simulation tests."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--op", help="check every output of one GLM operator, or of all of them"
    )
    parser.addoption(
        "--rows", type=int, help="text tokens per operator with --op (default: 1)"
    )


@pytest.fixture
def operator(request: pytest.FixtureRequest) -> list[str]:
    """Simulator plusargs that select the operator given by --op, if any."""
    op = request.config.getoption("--op")
    rows = request.config.getoption("--rows")
    if op is None and rows is None:
        return []
    if not op or (rows is not None and rows < 1):
        pytest.fail("--op needs a name, and --rows needs --op and a positive count")
    return [f"+op={op}", f"+rows={rows or 1}"]
