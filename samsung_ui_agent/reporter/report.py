from __future__ import annotations

import html
import json
from pathlib import Path

from ..persistence.db import AgentDB


def write_reports(db: AgentDB, session_id: str, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = db.summary(session_id)
    actions = db.list_recent_actions(session_id)
    graph = {
        "session_id": session_id,
        "nodes": db.list_states(session_id),
        "edges": db.list_transitions(session_id),
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    (output_dir / "graph.json").write_text(json.dumps(graph, indent=2, sort_keys=True), encoding="utf-8")

    rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(action['status'])}</td>"
        f"<td>{html.escape(action['action_type'])}</td>"
        f"<td>{html.escape(action['element_id'])}</td>"
        f"<td>{html.escape(action.get('reason') or '')}</td>"
        f"<td>{html.escape(action['state_fp'])}</td>"
        "</tr>"
        for action in actions
    )
    statuses = "".join(
        f"<li><strong>{html.escape(status)}</strong>: {count}</li>"
        for status, count in summary["statuses"].items()
    )
    report_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Samsung UI Agent Report</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 32px; color: #1f2937; }}
    h1 {{ font-size: 28px; margin-bottom: 8px; }}
    .metrics {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 20px 0; }}
    .metric {{ border: 1px solid #d1d5db; border-radius: 6px; padding: 12px 14px; min-width: 120px; }}
    .metric strong {{ display: block; font-size: 22px; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
    th, td {{ border-bottom: 1px solid #e5e7eb; text-align: left; padding: 8px; font-size: 13px; }}
    th {{ background: #f9fafb; }}
  </style>
</head>
<body>
  <h1>Samsung UI Agent Report</h1>
  <p>Session <code>{html.escape(session_id)}</code></p>
  <p>Artifacts: <code>summary.json</code>, <code>graph.json</code>, <code>session.sqlite</code></p>
  <div class="metrics">
    <div class="metric"><strong>{summary["states"]}</strong>states</div>
    <div class="metric"><strong>{summary["elements"]}</strong>elements</div>
    <div class="metric"><strong>{summary["actions"]}</strong>actions</div>
    <div class="metric"><strong>{summary["coverage_percent"]}%</strong>coverage</div>
  </div>
  <h2>Status Counts</h2>
  <ul>{statuses}</ul>
  <h2>Recent Actions</h2>
  <table>
    <thead><tr><th>Status</th><th>Action</th><th>Element</th><th>Reason</th><th>State</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</body>
</html>
"""
    (output_dir / "report.html").write_text(report_html, encoding="utf-8")
    return summary
