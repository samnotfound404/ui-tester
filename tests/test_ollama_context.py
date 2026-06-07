from samsung_ui_agent.config import AgentConfig
from samsung_ui_agent.engine.classifier import classify_element
from samsung_ui_agent.engine.graph import StateGraph
from samsung_ui_agent.models import Bounds, UIElement
from samsung_ui_agent.oracle.decider import ActionCandidate, build_decision_context


class State:
    fingerprint = "fp1"
    activity = "pkg/.Main"
    orientation = "portrait"
    depth = 1
    elements = []


def test_ollama_context_is_concise_and_candidate_based():
    cfg = AgentConfig(package="pkg", serial="serial", ollama_max_candidates=1)
    graph = StateGraph()
    graph.add_state("fp1", "pkg/.Main", 1, 3)
    button = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.Button",
        resource_id="pkg:id/open",
        text="Open",
        content_desc="",
        bounds=Bounds(0, 0, 100, 80),
        clickable=True,
    )
    candidate = ActionCandidate("c001", button, classify_element(button), "triple")
    memory = {
        "full_history": {"source": "sqlite", "retained": True},
        "global_coverage": {"actions": 20, "statuses": {"done": 10, "blocked": 2}},
        "current_state": {"status_counts": {"done": 3}},
        "recent_tests": [{"element_id": f"item_{i}", "status": "done"} for i in range(20)],
    }
    context = build_decision_context(State(), graph, [candidate], cfg, remaining_actions=7, memory=memory)

    assert context["budget"]["remaining_actions"] == 7
    assert context["graph"]["state_count"] == 1
    assert context["memory"]["full_history"]["source"] == "sqlite"
    assert context["candidates"][0]["candidate_id"] == "c001"
    assert "payload_json" not in context["candidates"][0]


def test_ollama_context_respects_character_budget():
    cfg = AgentConfig(package="pkg", serial="serial", ollama_max_candidates=50, ollama_context_max_chars=1800)
    graph = StateGraph()
    graph.add_state("fp1", "pkg/.Main", 1, 3)
    candidates = []
    for index in range(30):
        button = UIElement(
            index=index,
            package="pkg",
            class_name="android.widget.Button",
            resource_id=f"pkg:id/open_{index}",
            text=f"Open screen {index}",
            content_desc="",
            bounds=Bounds(0, index * 10, 100, index * 10 + 80),
            clickable=True,
        )
        candidates.append(ActionCandidate(f"c{index:03d}", button, classify_element(button), "triple"))
    memory = {
        "full_history": {"source": "sqlite", "retained": True},
        "global_coverage": {"actions": 200, "statuses": {"done": 100}},
        "recent_tests": [{"element_id": f"long_item_{i}" * 8, "status": "done"} for i in range(80)],
    }
    context = build_decision_context(State(), graph, candidates, cfg, remaining_actions=7, memory=memory)

    import json

    assert len(json.dumps(context, sort_keys=True, separators=(",", ":"))) <= cfg.ollama_context_max_chars
    assert len(context["candidates"]) < len(candidates)
