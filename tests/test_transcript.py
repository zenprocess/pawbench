"""Multi-turn transcript and request-error reporting, driven by a fake HTTP client."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from pawbench import cli, engine
from pawbench.orchestration import OrchestrationShape, run_with_shape

PLACEHOLDER = "(no result provided by scenario)"


class FakeResponse:
    def __init__(self, deltas: list[dict[str, Any]], status: int = 200, body: str = "") -> None:
        self.status = status
        self._body = body
        chunks = [d if "error" in d else {"choices": [{"delta": d}]} for d in deltas]
        self._lines = [f"data: {json.dumps(c)}\n".encode() for c in chunks] + [b"data: [DONE]\n"]

    async def __aenter__(self) -> FakeResponse:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise RuntimeError(f"status {self.status}")

    async def text(self) -> str:
        return self._body

    @property
    def content(self) -> Any:
        async def lines() -> Any:
            for line in self._lines:
                yield line

        return lines()


class FakeSession:
    """Replays queued responses (the last one repeats) and records each request's messages."""

    def __init__(self, *responses: FakeResponse | Exception) -> None:
        self._responses = list(responses)
        self.requests: list[list[dict[str, Any]]] = []

    async def __aenter__(self) -> FakeSession:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def post(self, url: str, json: dict[str, Any], timeout: Any) -> FakeResponse:
        self.requests.append([dict(m) for m in json["messages"]])
        response = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        if isinstance(response, Exception):
            raise response
        return response


def _calls(*calls: tuple[str, str]) -> dict[str, Any]:
    return {
        "tool_calls": [
            {"index": i, "id": call_id, "function": {"name": name, "arguments": "{}"}}
            for i, (call_id, name) in enumerate(calls)
        ]
    }


def _result(name: str, content: str, call_id: str = "auto") -> dict[str, str]:
    return {"tool_call_id": call_id, "name": name, "content": content}


def _second_request(deltas: list[dict[str, Any]], injected: list[dict[str, str]] | None) -> list[dict[str, Any]]:
    """Run two turns and return what the second request sent after the first user message."""
    second: dict[str, Any] = {"turn": 2, "content": "next"}
    if injected is not None:
        second["inject_tool_results"] = injected
    agent = {"id": "a", "name": "A", "turns": [{"turn": 1, "content": "go"}, second]}
    session = FakeSession(FakeResponse(deltas), FakeResponse([{"content": "done"}]))
    asyncio.run(engine.run_agent(session, "http://fake", "m", agent, []))
    messages = session.requests[1]
    assert [m["role"] for m in messages[:2]] == ["system", "user"]
    assert messages[-1] == {"role": "user", "content": "next"}
    return messages[2:-1]


def _answers(messages: list[dict[str, Any]]) -> dict[str, str]:
    """Check the transcript is one assistant message plus one answer per call; return id -> content."""
    assistant, *tool_messages = messages
    assert assistant["role"] == "assistant"
    assert [m["role"] for m in tool_messages] == ["tool"] * len(tool_messages)
    ids = [tc["id"] for tc in assistant["tool_calls"]]
    assert all(ids) and len(set(ids)) == len(ids)
    assert [m["tool_call_id"] for m in tool_messages] == ids
    return {m["tool_call_id"]: m["content"] for m in tool_messages}


class TestToolTranscript:
    def test_every_call_is_answered_once(self) -> None:
        sent = _second_request(
            [_calls(("c1", "write_file"), ("c2", "run_command"))],
            [_result("write_file", "written"), _result("run_command", "ran")],
        )
        assert _answers(sent) == {"c1": "written", "c2": "ran"}

    def test_fewer_results_than_calls(self) -> None:
        sent = _second_request(
            [_calls(("c1", "write_file"), ("c2", "write_file"), ("c3", "write_file"))],
            [_result("write_file", "written")],
        )
        assert _answers(sent) == {"c1": "written", "c2": PLACEHOLDER, "c3": PLACEHOLDER}

    @pytest.mark.parametrize("injected", [None, []])
    def test_no_results_injected(self, injected: list[dict[str, str]] | None) -> None:
        sent = _second_request([_calls(("c1", "write_file"))], injected)
        assert _answers(sent) == {"c1": PLACEHOLDER}

    def test_more_results_than_calls(self) -> None:
        sent = _second_request(
            [_calls(("c1", "write_file"))], [_result("write_file", "first"), _result("write_file", "second")]
        )
        assert _answers(sent) == {"c1": "first"}

    def test_results_match_by_name_then_by_order(self) -> None:
        sent = _second_request(
            [_calls(("c1", "read_file"), ("c2", "run_command"), ("c3", "write_file"))],
            [_result("write_file", "written"), _result("other", "leftover")],
        )
        assert _answers(sent) == {"c1": "leftover", "c2": PLACEHOLDER, "c3": "written"}

    def test_explicit_id_wins(self) -> None:
        sent = _second_request(
            [_calls(("c1", "write_file"), ("c2", "write_file"))],
            [_result("write_file", "any"), _result("write_file", "for c2", "c2")],
        )
        assert _answers(sent) == {"c1": "any", "c2": "for c2"}

    @pytest.mark.parametrize("call_id", ["", "same"])
    def test_missing_or_repeated_ids_are_made_unique(self, call_id: str) -> None:
        sent = _second_request([_calls((call_id, "write_file"), (call_id, "write_file"))], [])
        assert list(_answers(sent).values()) == [PLACEHOLDER, PLACEHOLDER]


class TestReasoningContent:
    def test_returned_when_the_provider_sent_it(self) -> None:
        sent = _second_request(
            [{"reasoning_content": "think "}, {"reasoning_content": "hard"}, _calls(("c1", "write_file"))],
            [_result("write_file", "written")],
        )
        assert sent[0]["reasoning_content"] == "think hard"

    @pytest.mark.parametrize("extra", [{}, {"reasoning_content": None}])
    def test_absent_when_the_provider_did_not(self, extra: dict[str, Any]) -> None:
        sent = _second_request([{**_calls(("c1", "write_file")), **extra}], [_result("write_file", "written")])
        assert "reasoning_content" not in sent[0]


REJECTED = FakeResponse([], status=400, body='{"error": "insufficient tool messages"}')


def _run_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scenario: dict[str, Any], session: FakeSession, *args: str
) -> None:
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario))
    monkeypatch.setattr(engine.aiohttp, "ClientSession", lambda: session)
    argv = ["pawbench", "--mock", "--no-saturation", "--no-quality-analysis", "--concurrency", "1"]
    monkeypatch.setattr(sys, "argv", [*argv, "--scenario", str(path), *args])
    cli.main()


class TestRequestErrors:
    @pytest.mark.parametrize(
        ("failure", "message"),
        [
            (REJECTED, "HTTP 400"),
            (REJECTED, "insufficient tool messages"),
            (FakeResponse([{"error": {"message": "overloaded"}}]), "overloaded"),
            (asyncio.TimeoutError(), "TimeoutError"),
        ],
    )
    def test_visible_in_json_report(
        self,
        failure: FakeResponse | Exception,
        message: str,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        sample_scenario: dict[str, Any],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _run_cli(monkeypatch, tmp_path, sample_scenario, FakeSession(failure), "--json")
        report = json.loads(capsys.readouterr().out)["scenarios"][0]
        assert (report["request_count"], report["error_count"]) == (1, 1)
        assert message in report["errors"][0]
        assert report["avg_quality"] == 0

    def test_visible_in_cli_output(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        sample_scenario: dict[str, Any],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _run_cli(monkeypatch, tmp_path, sample_scenario, FakeSession(REJECTED))
        out = capsys.readouterr().out
        assert "ERRORS: 1/1 requests failed (HTTP 400" in out
        assert "REQUEST ERRORS" in out

    def test_clean_run_reports_no_errors(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        sample_scenario: dict[str, Any],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        session = FakeSession(FakeResponse([{"content": "hello"}]))
        _run_cli(monkeypatch, tmp_path, sample_scenario, session)
        assert "ERRORS" not in capsys.readouterr().out

    def test_crashed_agent_is_counted(self, monkeypatch: pytest.MonkeyPatch, sample_scenario: dict[str, Any]) -> None:
        async def crash(*args: Any, **kwargs: Any) -> None:
            raise asyncio.TimeoutError

        monkeypatch.setattr(engine, "run_agent", crash)
        report, _ = cli._run_scenario("http://fake", "m", sample_scenario, [2], 1)
        assert (report.request_count, report.error_count, report.errors) == (2, 2, ["TimeoutError"])

    def test_failed_turn_without_expectations_scores_zero(self) -> None:
        agent = {"id": "a", "name": "A", "turns": [{"turn": 1, "content": "go"}]}
        result = asyncio.run(engine.run_agent(FakeSession(REJECTED), "http://fake", "m", agent, []))
        assert result.avg_quality == 0

    def test_visible_in_orchestration_results(
        self, monkeypatch: pytest.MonkeyPatch, sample_scenario: dict[str, Any]
    ) -> None:
        monkeypatch.setattr(engine.aiohttp, "ClientSession", lambda: FakeSession(REJECTED))
        result = asyncio.run(run_with_shape("http://fake", "m", sample_scenario, OrchestrationShape.SCATTER_GATHER))
        errors = result.to_dict()["request_errors"]
        assert len(errors) == 2  # one worker plus the merge turn
        assert all(e.startswith("HTTP 400") for e in errors)
