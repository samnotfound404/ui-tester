from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Protocol

from ..config import AgentConfig
from ..engine.classifier import Classification
from ..engine.graph import StateGraph
from ..models import UIElement
from .ollama import OllamaClient, OllamaError
from .prompts import ACTION_DECISION_SYSTEM, ACTION_DECISION_USER


@dataclass(frozen=True, slots=True)
class ActionCandidate:
    candidate_id: str
    element: UIElement
    classification: Classification
    triple_key: str


@dataclass(frozen=True, slots=True)
class ActionDecision:
    candidate_id: str
    reason: str
    confidence: float
    source: str


class Decider(Protocol):
    def choose(
        self,
        state: object,
        graph: StateGraph,
        candidates: list[ActionCandidate],
        remaining_actions: int,
        memory: dict[str, Any] | None = None,
    ) -> ActionDecision | None:
        ...


class OllamaActionDecider:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.disabled = False
        self.last_error: str | None = None
        self.client = OllamaClient(
            model=cfg.ollama_model,
            base_url=cfg.ollama_base_url,
            timeout=cfg.ollama_timeout,
        )

    def choose(
        self,
        state: object,
        graph: StateGraph,
        candidates: list[ActionCandidate],
        remaining_actions: int,
        memory: dict[str, Any] | None = None,
    ) -> ActionDecision | None:
        if self.disabled:
            return None
        if not candidates:
            return None
        context = build_decision_context(state, graph, candidates, self.cfg, remaining_actions, memory)
        user = ACTION_DECISION_USER.format(context_json=json.dumps(context, sort_keys=True, separators=(",", ":")))
        try:
            raw = self.client.chat_json(ACTION_DECISION_SYSTEM, user)
        except OllamaError as exc:
            self.last_error = str(exc)
            if self.cfg.ollama_disable_after_failure:
                self.disabled = True
            return None

        candidate_id = str(raw.get("candidate_id", "")).strip()
        valid_ids = {candidate.candidate_id for candidate in candidates}
        if candidate_id not in valid_ids:
            return None

        try:
            confidence = float(raw.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(confidence, 1.0))
        reason = str(raw.get("reason", "ollama decision")).strip()[:160]
        return ActionDecision(candidate_id, reason or "ollama decision", confidence, "ollama")


def build_decision_context(
    state: object,
    graph: StateGraph,
    candidates: list[ActionCandidate],
    cfg: AgentConfig,
    remaining_actions: int,
    memory: dict[str, Any] | None = None,
) -> dict[str, object]:
    max_candidates = max(1, min(cfg.ollama_max_candidates, len(candidates)))
    while max_candidates > 1:
        context = _raw_context(state, graph, candidates[:max_candidates], cfg, remaining_actions, memory)
        if _json_size(context) <= cfg.ollama_context_max_chars:
            return context
        max_candidates = max(1, max_candidates // 2)

    context = _raw_context(state, graph, candidates[:1], cfg, remaining_actions, _trim_memory(memory))
    if _json_size(context) <= cfg.ollama_context_max_chars:
        return context
    context["graph"] = graph.concise_summary(getattr(state, "fingerprint", ""), limit=2)
    context["memory"] = _minimal_memory(memory)
    return context


def _raw_context(
    state: object,
    graph: StateGraph,
    candidates: list[ActionCandidate],
    cfg: AgentConfig,
    remaining_actions: int,
    memory: dict[str, Any] | None,
) -> dict[str, object]:
    return {
        "objective": "exercise reachable UI actions while staying safe",
        "budget": {
            "max_depth": cfg.max_depth,
            "remaining_actions": remaining_actions,
            "context_max_chars": cfg.ollama_context_max_chars,
        },
        "state": {
            "fingerprint": getattr(state, "fingerprint", ""),
            "activity": getattr(state, "activity", ""),
            "orientation": getattr(state, "orientation", ""),
            "depth": getattr(state, "depth", 0),
            "element_count": len(getattr(state, "elements", [])),
        },
        "graph": graph.concise_summary(getattr(state, "fingerprint", ""), limit=cfg.ollama_graph_recent_limit),
        "memory": memory or {},
        "candidates": [_candidate_payload(candidate) for candidate in candidates],
    }


def _candidate_payload(candidate: ActionCandidate) -> dict[str, object]:
    element = candidate.element
    classification = candidate.classification
    return {
        "candidate_id": candidate.candidate_id,
        "element_id": element.element_id,
        "label": element.label[:80],
        "class": element.class_name.rsplit(".", 1)[-1],
        "resource_id": element.resource_id.rsplit("/", 1)[-1],
        "package": element.package,
        "bounds": element.bounds.as_tuple(),
        "enabled": element.enabled,
        "clickable": element.clickable,
        "checkable": element.checkable,
        "scrollable": element.scrollable,
        "element_type": classification.element_type,
        "action_type": classification.action_type,
        "rule_reason": classification.reason,
    }


def _json_size(value: dict[str, object]) -> int:
    return len(json.dumps(value, sort_keys=True, separators=(",", ":")))


def _trim_memory(memory: dict[str, Any] | None) -> dict[str, Any]:
    if not memory:
        return {}
    trimmed = dict(memory)
    if "recent_tests" in trimmed:
        trimmed["recent_tests"] = trimmed["recent_tests"][:4]
    if "visited_activities" in trimmed:
        trimmed["visited_activities"] = trimmed["visited_activities"][:8]
    if "action_type_status_counts" in trimmed:
        trimmed["action_type_status_counts"] = trimmed["action_type_status_counts"][:10]
    return trimmed


def _minimal_memory(memory: dict[str, Any] | None) -> dict[str, Any]:
    if not memory:
        return {}
    return {
        "full_history": memory.get("full_history", {}),
        "global_coverage": memory.get("global_coverage", {}),
        "current_state": memory.get("current_state", {}),
    }
