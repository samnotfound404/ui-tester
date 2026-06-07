from pathlib import Path
from tempfile import TemporaryDirectory

from samsung_ui_agent.models import Bounds, UIElement
from samsung_ui_agent.persistence.db import AgentDB
from samsung_ui_agent.reporter.report import write_reports


def test_report_writes_graph_json():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        db = AgentDB(root / "session.sqlite")
        session = db.create_session("pkg", "serial", "normal")
        element = UIElement(
            index=1,
            package="pkg",
            class_name="android.widget.Button",
            resource_id="pkg:id/open",
            text="Open",
            content_desc="",
            bounds=Bounds(0, 0, 100, 80),
            clickable=True,
        )
        db.insert_state(session, "fp1", "pkg/.Main", "portrait", 0, [element])
        db.insert_state(session, "fp2", "pkg/.Next", "portrait", 1, [element])
        db.add_transition(session, "fp1", "fp2", element.element_id, "tap")
        write_reports(db, session, root / "out")
        assert (root / "out" / "graph.json").exists()
        db.close()


def test_db_coverage_memory_summarizes_tested_history():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        db = AgentDB(root / "session.sqlite")
        session = db.create_session("pkg", "serial", "normal")
        element = UIElement(
            index=1,
            package="pkg",
            class_name="android.widget.Button",
            resource_id="pkg:id/open",
            text="Open",
            content_desc="",
            bounds=Bounds(0, 0, 100, 80),
            clickable=True,
        )
        db.insert_state(session, "fp1", "pkg/.Main", "portrait", 0, [element])
        db.mark_action(f"{session}:fp1:{element.element_id}:tap", session, "fp1", element.element_id, "tap", "done", "tested")
        memory = db.coverage_memory(session, "fp1", recent_limit=3)

        assert memory["full_history"]["retained"]
        assert memory["global_coverage"]["actions"] == 1
        assert memory["current_state"]["status_counts"]["done"] == 1
        assert memory["recent_tests"][0]["status"] == "done"
        db.close()
