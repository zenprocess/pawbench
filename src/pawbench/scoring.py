"""Quality scoring and efficiency metrics — format-agnostic."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from pawbench.complexity import ComplexityTier, tier_for_turn
from pawbench.types import AgentResult, TurnResult


# ---------------------------------------------------------------------------
# Built-in format validators (users can provide their own)
# ---------------------------------------------------------------------------


def key_value_format_validator(required_keys: list[str]) -> Callable[[str], dict[str, Any]]:
    """Validator for KEY:value line-based formats (e.g., STATUS:ok, FILES_CREATED:...)."""

    def validate(text: str) -> dict[str, Any]:
        result: dict[str, Any] = {"compliant": False, "fields": {}, "missing_keys": []}
        stripped = text.strip()
        if not stripped:
            result["missing_keys"] = required_keys
            return result

        for line in stripped.split("\n"):
            line = line.strip()
            if ":" in line:
                key, val = line.split(":", 1)
                result["fields"][key.strip()] = val.strip()

        found = set(result["fields"].keys())
        result["missing_keys"] = [k for k in required_keys if k not in found]
        result["compliant"] = len(result["missing_keys"]) == 0

        # Check first line starts with first required key
        if required_keys and stripped.split("\n")[0].strip().startswith(required_keys[0] + ":"):
            result["first_key_correct"] = True
        else:
            result["first_key_correct"] = False

        return result

    return validate


def json_format_validator(required_fields: list[str] | None = None) -> Callable[[str], dict[str, Any]]:
    """Validator for JSON output format."""

    def validate(text: str) -> dict[str, Any]:
        result: dict[str, Any] = {"compliant": False, "fields": {}, "parse_error": ""}
        stripped = text.strip()
        # Extract JSON from markdown code blocks if wrapped
        match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", stripped, re.DOTALL)
        if match:
            stripped = match.group(1).strip()
        try:
            parsed = json.loads(stripped)
            result["fields"] = parsed if isinstance(parsed, dict) else {"_value": parsed}
            if required_fields:
                missing = [f for f in required_fields if f not in result["fields"]]
                result["compliant"] = len(missing) == 0
                result["missing_keys"] = missing
            else:
                result["compliant"] = True
        except json.JSONDecodeError as e:
            result["parse_error"] = str(e)
        return result

    return validate


# ---------------------------------------------------------------------------
# Turn-level quality scoring
# ---------------------------------------------------------------------------


def score_turn(turn_spec: dict[str, Any], result: TurnResult) -> float:
    """Score quality 0-1 based on expected outcomes defined in the scenario."""
    if result.error:
        return 0.0

    expect = turn_spec.get("expect", {})
    scores: list[float] = []

    if "tool_calls_min" in expect:
        scores.append(1.0 if len(result.tool_calls) >= expect["tool_calls_min"] else 0.0)

    if "tool_name_any" in expect:
        names = {tc.get("function", {}).get("name", "") for tc in result.tool_calls}
        scores.append(1.0 if names & set(expect["tool_name_any"]) else 0.0)

    if "output_mentions" in expect:
        text_lower = result.output_text.lower()
        tool_text = json.dumps(result.tool_calls).lower() if result.tool_calls else ""
        combined = text_lower + " " + tool_text
        found = sum(1 for kw in expect["output_mentions"] if kw.lower() in combined)
        scores.append(found / len(expect["output_mentions"]))

    if "steering_followed" in expect:
        steering_keywords = expect.get("steering_keywords", ["size-guide", "size_guide", "wishlist"])
        all_text = json.dumps(result.tool_calls).lower() + " " + result.output_text.lower()
        result.steering_followed = any(kw in all_text for kw in steering_keywords)
        scores.append(1.0 if result.steering_followed else 0.0)

    return sum(scores) / len(scores) if scores else 1.0


# ---------------------------------------------------------------------------
# Efficiency metrics
# ---------------------------------------------------------------------------


def _resolve_agent_spec(agent_id: str, agent_lookup: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Look up the scenario agent spec, tolerating parallel-dispatch suffixes."""
    spec = agent_lookup.get(agent_id)
    if spec is not None:
        return spec
    for stem, candidate in agent_lookup.items():
        if agent_id.startswith(stem):
            return candidate
    return {}


def _turn_spec_at(agent_spec: dict[str, Any], turn_index: int) -> dict[str, Any]:
    """Safe positional lookup of a turn spec by zero-based index."""
    turns = agent_spec.get("turns", [])
    if 0 <= turn_index < len(turns):
        return turns[turn_index]
    return {}


def _resolve_tier(
    turn_spec: dict[str, Any],
    agent_tier: ComplexityTier | None,
    scenario_tier: ComplexityTier | None,
) -> ComplexityTier:
    """Apply the canonical priority: turn → agent → scenario → inference."""
    return (
        ComplexityTier.parse(turn_spec.get("complexity_tier"))
        or agent_tier
        or scenario_tier
        or tier_for_turn(turn_spec)
    )


def quality_by_tier(
    agents: list[AgentResult],
    scenario: dict[str, Any],
) -> dict[str, float]:
    """Aggregate per-tier quality across all agents in a scenario.

    Spec 009 / B2 — stratifies quality by complexity tier so aggregate
    numbers can't mask tier-specific cliffs. Tier resolution priority:
    turn-level → agent-level → scenario-level → heuristic inference.
    """
    scenario_tier = ComplexityTier.parse(scenario.get("complexity_tier"))
    agent_lookup = {a["id"]: a for a in scenario.get("agents", [])}
    by_tier: dict[str, list[float]] = {}

    for agent_result in agents:
        if agent_result.error:
            continue
        agent_spec = _resolve_agent_spec(agent_result.agent_id, agent_lookup)
        agent_tier = ComplexityTier.parse(agent_spec.get("complexity_tier"))

        for turn_result in agent_result.turns:
            turn_spec = _turn_spec_at(agent_spec, turn_result.turn - 1)
            tier = _resolve_tier(turn_spec, agent_tier, scenario_tier)
            turn_result.complexity_tier = tier.value
            by_tier.setdefault(tier.value, []).append(turn_result.quality_score)

    return {tier: sum(scores) / len(scores) for tier, scores in by_tier.items() if scores}


def useful_ratio(text: str, tool_calls: list[dict[str, Any]] | None = None) -> float:
    """Ratio of useful content. Tool call arguments (code) count as 100% useful."""
    tc_chars = sum(len(tc.get("function", {}).get("arguments", "")) for tc in (tool_calls or []))
    text_chars = len(text.strip())
    total = tc_chars + text_chars
    if total == 0:
        return 0.0

    useful_chars = tc_chars
    if text.strip():
        filler = re.compile(r"^(Sure|Here|I'll|Let me|Of course|Certainly|Great|This|The above|Below)")
        useful_chars += sum(len(l) for l in text.strip().split("\n") if l.strip() and not filler.match(l.strip()))

    return min(useful_chars / max(total, 1), 1.0)
