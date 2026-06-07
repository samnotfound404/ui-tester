from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class GraphNode:
    fingerprint: str
    activity: str
    depth: int
    element_count: int


@dataclass(slots=True)
class GraphEdge:
    from_fp: str
    to_fp: str
    element_id: str
    action_type: str


@dataclass(slots=True)
class StateGraph:
    nodes: dict[str, GraphNode] = field(default_factory=dict)
    edges: list[GraphEdge] = field(default_factory=list)

    def add_state(self, fingerprint: str, activity: str, depth: int, element_count: int) -> None:
        self.nodes.setdefault(
            fingerprint,
            GraphNode(
                fingerprint=fingerprint,
                activity=activity,
                depth=depth,
                element_count=element_count,
            ),
        )

    def add_transition(self, from_fp: str, to_fp: str, element_id: str, action_type: str) -> None:
        self.edges.append(GraphEdge(from_fp, to_fp, element_id, action_type))

    def has_state(self, fingerprint: str) -> bool:
        return fingerprint in self.nodes

    def depth(self, fingerprint: str) -> int:
        node = self.nodes.get(fingerprint)
        return node.depth if node else 0

    def concise_summary(self, current_fp: str, limit: int = 12) -> dict[str, object]:
        recent_nodes = sorted(self.nodes.values(), key=lambda node: node.depth)[-limit:]
        recent_edges = self.edges[-limit:]
        return {
            "current": current_fp,
            "state_count": len(self.nodes),
            "transition_count": len(self.edges),
            "recent_states": [
                {
                    "fp": node.fingerprint,
                    "activity": node.activity.rsplit("/", 1)[-1],
                    "depth": node.depth,
                    "elements": node.element_count,
                }
                for node in recent_nodes
            ],
            "recent_transitions": [
                {
                    "from": edge.from_fp,
                    "to": edge.to_fp,
                    "element_id": edge.element_id,
                    "action": edge.action_type,
                }
                for edge in recent_edges
            ],
        }
