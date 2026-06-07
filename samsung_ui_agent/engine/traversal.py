from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from .classifier import Classification, classify_element
from .graph import StateGraph
from ..config import AgentConfig
from ..controller.device import DeviceController, DeviceError
from ..models import UIElement
from ..oracle.decider import ActionCandidate, ActionDecision, OllamaActionDecider
from ..persistence.db import AgentDB
from ..safety.destructive import block_reason
from .fingerprint import fingerprint_from_tokens, should_alias_fingerprint, structural_tokens


SAFE_SYSTEM_DIALOG_RE = re.compile(
    r"^(ok|allow|allow all|while using.*|only this time|continue|close|close app|wait|cancel|not now)$",
    re.IGNORECASE,
)
UNSAFE_SYSTEM_DIALOG_RE = re.compile(r"\b(deny|don't|do not|settings|force close)\b", re.IGNORECASE)


@dataclass(slots=True)
class ObservedState:
    fingerprint: str
    activity: str
    orientation: str
    elements: list[UIElement]
    depth: int


class TraversalEngine:
    def __init__(self, cfg: AgentConfig, device: DeviceController, db: AgentDB, session_id: str):
        self.cfg = cfg
        self.device = device
        self.db = db
        self.session_id = session_id
        self.visited: set[str] = set()
        self.remaining_actions = cfg.max_actions
        self.root_fp: str | None = None
        self.graph = StateGraph()
        self.decider = OllamaActionDecider(cfg) if cfg.use_ollama_decider else None
        self.state_signatures: dict[str, tuple[str, str, list[dict[str, object]]]] = {}

    def run(self) -> None:
        self.device.launch_app()
        self.device.wait_for_ui_stable()
        root = self.observe_state(depth=0)
        self.root_fp = root.fingerprint
        self.explore(root)

    def observe_state(self, depth: int) -> ObservedState:
        self.device.wait_for_ui_stable()
        activity = self.device.current_activity()
        orientation = self.device.orientation()
        screen_size = self.device.screen_size()
        elements = self.device.dump_elements()
        tokens = structural_tokens(elements, screen_size)
        raw_fingerprint = fingerprint_from_tokens(activity, tokens, orientation)
        fingerprint = self.canonical_fingerprint(raw_fingerprint, activity, orientation, tokens)
        self.db.insert_state(self.session_id, fingerprint, activity, orientation, depth, elements)
        self.db.insert_elements(self.session_id, fingerprint, elements)
        self.graph.add_state(fingerprint, activity, depth, len(elements))
        self.state_signatures.setdefault(fingerprint, (activity, orientation, tokens))
        return ObservedState(fingerprint, activity, orientation, elements, depth)

    def canonical_fingerprint(
        self,
        raw_fingerprint: str,
        activity: str,
        orientation: str,
        tokens: list[dict[str, object]],
    ) -> str:
        if raw_fingerprint in self.state_signatures:
            return raw_fingerprint
        for known_fp, (known_activity, known_orientation, known_tokens) in self.state_signatures.items():
            if known_activity != activity or known_orientation != orientation:
                continue
            if should_alias_fingerprint(tokens, known_tokens, self.cfg.fingerprint_alias_similarity):
                return known_fp
        return raw_fingerprint

    def explore(self, state: ObservedState) -> bool:
        if state.fingerprint in self.visited:
            return True
        self.visited.add(state.fingerprint)

        candidates = self.build_candidates(state)

        while candidates:
            if self.remaining_actions <= 0:
                return False
            candidate, decision = self.choose_candidate(state, candidates)
            candidates = [item for item in candidates if item.candidate_id != candidate.candidate_id]
            if not self.process_element(state, candidate.element, candidate.classification, decision):
                return False
        return True

    def build_candidates(self, state: ObservedState) -> list[ActionCandidate]:
        elements = sorted(
            [element for element in state.elements if element.is_interactive],
            key=lambda element: (element.bounds.top, element.bounds.left, element.label, element.element_id),
        )
        candidates: list[ActionCandidate] = []
        for index, element in enumerate(elements, start=1):
            classification = classify_element(element, self.cfg.default_input_text)
            triple_key = f"{self.session_id}:{state.fingerprint}:{element.element_id}:{classification.action_type}"
            if self.db.action_exists(triple_key):
                continue
            candidates.append(
                ActionCandidate(
                    candidate_id=f"c{index:03d}",
                    element=element,
                    classification=classification,
                    triple_key=triple_key,
                )
            )
        return candidates

    def choose_candidate(
        self,
        state: ObservedState,
        candidates: list[ActionCandidate],
    ) -> tuple[ActionCandidate, ActionDecision | None]:
        decision = None
        if self.decider is not None:
            memory = self.db.coverage_memory(
                self.session_id,
                state.fingerprint,
                self.cfg.ollama_memory_recent_actions,
            )
            decision = self.decider.choose(state, self.graph, candidates, self.remaining_actions, memory)
            if decision is not None:
                for candidate in candidates:
                    if candidate.candidate_id == decision.candidate_id:
                        return candidate, decision
        return candidates[0], None

    def process_element(
        self,
        state: ObservedState,
        element: UIElement,
        classification: Classification,
        decision: ActionDecision | None = None,
    ) -> bool:
        action_type = classification.action_type
        triple_key = f"{self.session_id}:{state.fingerprint}:{element.element_id}:{action_type}"
        if self.db.action_exists(triple_key):
            return True

        if element.package in self.cfg.excluded_packages:
            self.mark(triple_key, state, element, action_type, "excluded_package", "excluded package")
            return True

        if element.package in self.cfg.system_dialog_packages and element.package != self.cfg.package:
            if not self.safe_system_dialog_action(element):
                self.mark(triple_key, state, element, action_type, "system_dialog_skipped", "unsafe system dialog control")
                return True

        reason = block_reason(element, state.activity)
        if reason == "destructive_activity" or (reason and not self.cfg.allow_destructive):
            self.mark(triple_key, state, element, action_type, "blocklisted", reason)
            return True

        if classification.element_type in {"dead", "conditional"} or action_type == "none":
            self.mark(triple_key, state, element, action_type, classification.element_type, classification.reason)
            return True

        if state.depth >= self.cfg.max_depth and classification.element_type in {"navigational", "gesture_only"}:
            self.mark(triple_key, state, element, action_type, "depth_exceeded", "maximum depth reached")
            return True

        if not self.ensure_state(state):
            self.mark(triple_key, state, element, action_type, "state_lost", "could not return to source state")
            return False

        before_path = self.take_screenshot(state, element, "before")
        self.remaining_actions -= 1

        try:
            executed = self.device.perform_action(element, action_type, classification.input_value)
        except DeviceError as exc:
            self.mark(triple_key, state, element, action_type, "device_error", str(exc), {"remaining": self.remaining_actions})
            return True
        except Exception as exc:
            self.mark(triple_key, state, element, action_type, "action_error", repr(exc), {"remaining": self.remaining_actions})
            return True

        if not executed:
            self.mark(triple_key, state, element, action_type, "unsupported_action", classification.reason)
            return True

        stable = self.device.wait_for_ui_stable()
        if not self.device.is_app_foreground():
            self.mark(
                triple_key,
                state,
                element,
                action_type,
                "app_exit",
                "action left target app",
                {"before_screenshot": str(before_path) if before_path else None},
            )
            self.device.launch_app()
            self.device.wait_for_ui_stable()
            return self.ensure_state(state)

        after = self.observe_state(depth=state.depth + 1)
        after_path = self.take_screenshot(after, element, "after")
        details = {
            "classification": classification.element_type,
            "stable": stable,
            "before_screenshot": str(before_path) if before_path else None,
            "after_screenshot": str(after_path) if after_path else None,
            "remaining": self.remaining_actions,
        }
        if decision is not None:
            details["decision_source"] = decision.source
            details["decision_reason"] = decision.reason
            details["decision_confidence"] = decision.confidence

        if after.fingerprint == state.fingerprint:
            status = "done" if classification.element_type == "stateful" else "no_op"
            self.mark(triple_key, state, element, action_type, status, classification.reason, details)
            return True

        self.db.add_transition(self.session_id, state.fingerprint, after.fingerprint, element.element_id, action_type)
        self.graph.add_transition(state.fingerprint, after.fingerprint, element.element_id, action_type)
        self.mark(triple_key, state, element, action_type, "done", classification.reason, details)

        if after.fingerprint not in self.visited and after.depth <= self.cfg.max_depth:
            if not self.explore(after):
                return False

        return self.return_after_action(state, action_type, element)

    def ensure_state(self, expected: ObservedState) -> bool:
        current = self.observe_state(expected.depth)
        if current.fingerprint == expected.fingerprint:
            return True
        for _ in range(self.cfg.back_retries):
            self.device.press_back()
            current = self.observe_state(expected.depth)
            if current.fingerprint == expected.fingerprint:
                return True
        if expected.fingerprint == self.root_fp:
            self.device.launch_app()
            current = self.observe_state(0)
            return current.fingerprint == expected.fingerprint
        return False

    def return_after_action(self, expected: ObservedState, action_type: str, element: UIElement) -> bool:
        if action_type.startswith("swipe_"):
            self.device.reverse_swipe(action_type, element)
            if self.observe_state(expected.depth).fingerprint == expected.fingerprint:
                return True

        for _ in range(self.cfg.back_retries):
            current = self.observe_state(expected.depth)
            if current.fingerprint == expected.fingerprint:
                return True
            self.device.press_back()

        if expected.fingerprint == self.root_fp:
            self.device.launch_app()
            return self.observe_state(0).fingerprint == expected.fingerprint
        return False

    def take_screenshot(self, state: ObservedState, element: UIElement, phase: str) -> Path | None:
        if not self.cfg.screenshot_each_action:
            return None
        path = self.cfg.screenshot_dir / f"{state.fingerprint}_{element.element_id}_{phase}.png"
        safe_name = "".join(char if char.isalnum() or char in "._-" else "_" for char in path.name)
        path = path.with_name(safe_name)
        try:
            self.device.screenshot(path)
            return path
        except Exception:
            return None

    def mark(
        self,
        triple_key: str,
        state: ObservedState,
        element: UIElement,
        action_type: str,
        status: str,
        reason: str | None = None,
        details: dict[str, object] | None = None,
    ) -> None:
        self.db.mark_action(
            triple_key,
            self.session_id,
            state.fingerprint,
            element.element_id,
            action_type,
            status,
            reason,
            details,
        )

    @staticmethod
    def safe_system_dialog_action(element: UIElement) -> bool:
        label = element.label.strip()
        if not label or UNSAFE_SYSTEM_DIALOG_RE.search(label):
            return False
        return bool(SAFE_SYSTEM_DIALOG_RE.search(label))
