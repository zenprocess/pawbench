"""Scenario loading: schema check, default run, and errors for user-supplied files."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pawbench import cli

# Port 1 is never listening, so these runs cannot reach a real endpoint.
CLOSED_ENDPOINT = "http://127.0.0.1:1"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pawbench.cli", "--endpoint", CLOSED_ENDPOINT, *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_default_mock_run_completes() -> None:
    result = _run_cli("--mock", "--json", "--concurrency", "1", "--no-quality-analysis")
    assert result.returncode == 0, result.stderr
    ids = {s["scenario_id"] for s in json.loads(result.stdout)["scenarios"]}
    assert ids == {s["id"] for s in cli._load_scenarios()}
    assert "bug-fix" in ids


def test_only_the_non_scenario_file_is_skipped(capsys: pytest.CaptureFixture[str]) -> None:
    loaded = {s["id"] for s in cli._load_scenarios()}
    files = {p.name: json.loads(p.read_text()) for p in cli.SCENARIOS_DIR.glob("*.json")}
    expected = {data["id"] for name, data in files.items() if name != "endpoint_contracts.json"}
    assert loaded == expected
    assert "endpoint_contracts.json" in capsys.readouterr().err


def test_builtin_exclusion_uses_the_schema_not_the_file_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_scenario: dict
) -> None:
    # A valid scenario under the "bad" name loads; a non-scenario under another name does not.
    (tmp_path / "endpoint_contracts.json").write_text(json.dumps(sample_scenario))
    (tmp_path / "anything.json").write_text(json.dumps({"service": {"endpoints": []}}))
    monkeypatch.setattr(cli, "SCENARIOS_DIR", tmp_path)
    assert [s["id"] for s in cli._load_scenarios()] == ["test-scenario"]


def test_user_scenario_loads(tmp_path: Path, sample_scenario: dict) -> None:
    path = tmp_path / "mine.json"
    path.write_text(json.dumps(sample_scenario))
    assert cli._load_scenarios([path]) == [sample_scenario]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"service": {"endpoints": []}}', "needs a non-empty 'name'"),
        ("[]", "must be a JSON object"),
        ("{not json", "not valid JSON"),
        ('{"id": "x", "name": "X", "agents": [{"id": "a", "name": "A"}], "tools_schema": []}', "agents[0]"),
        (
            '{"id": "x", "name": "X", "agents": [{"id": "a", "name": "A", "turns": [{}]}], "tools_schema": []}',
            "agents[0].turns[0]",
        ),
        (
            '{"id": "x", "name": "X", "agents": [{"id": "a", "name": "A", "turns": [{"turn": 1}]}]}',
            "'tools_schema'",
        ),
        (None, "cannot read scenario"),
    ],
)
def test_malformed_user_scenario_is_a_clear_error(tmp_path: Path, content: str | None, expected: str) -> None:
    path = tmp_path / "broken.json"
    if content is not None:
        path.write_text(content)
    result = _run_cli("--mock", "--no-saturation", "--scenario", str(path))
    assert result.returncode == 2
    assert "broken.json" in result.stderr
    assert expected in result.stderr
    assert "Traceback" not in result.stderr
