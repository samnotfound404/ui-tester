from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .config import AgentConfig
from .controller.device import DeviceController, DeviceError
from .engine.traversal import TraversalEngine
from .persistence.db import AgentDB
from .reporter.report import write_reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Small Samsung Android UI traversal agent.")
    parser.add_argument("--package", required=True, help="Target Android package name.")
    parser.add_argument("--serial", help="ADB serial. Required when multiple devices are attached.")
    parser.add_argument("--output", type=Path, default=Path("output/run"), help="Output directory.")
    parser.add_argument("--db", type=Path, help="SQLite DB path. Defaults to <output>/session.sqlite.")
    parser.add_argument("--mode", choices=["normal", "first_run"], default="normal")
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--max-actions", type=int, default=150)
    parser.add_argument("--default-input-text", default="Test")
    parser.add_argument("--auto-grant-permissions", action="store_true")
    parser.add_argument("--allow-destructive", action="store_true")
    parser.add_argument("--keep-animations", action="store_true")
    parser.add_argument("--no-screenshots", action="store_true")
    parser.add_argument("--no-ollama", action="store_true", help="Use deterministic traversal order instead of Ollama planning.")
    parser.add_argument("--ollama-model", default="qwen3:4b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--ollama-timeout", type=float, default=12.0)
    parser.add_argument("--ollama-max-candidates", type=int, default=20)
    parser.add_argument("--ollama-context-chars", type=int, default=12000)
    return parser


def config_from_args(args: argparse.Namespace) -> AgentConfig:
    return AgentConfig(
        package=args.package,
        serial=args.serial,
        output_dir=args.output,
        db_path=args.db,
        mode=args.mode,
        max_depth=args.max_depth,
        max_actions=args.max_actions,
        default_input_text=args.default_input_text,
        auto_grant_permissions=args.auto_grant_permissions,
        allow_destructive=args.allow_destructive,
        disable_animations=not args.keep_animations,
        screenshot_each_action=not args.no_screenshots,
        use_ollama_decider=not args.no_ollama,
        ollama_model=args.ollama_model,
        ollama_base_url=args.ollama_url,
        ollama_timeout=args.ollama_timeout,
        ollama_max_candidates=args.ollama_max_candidates,
        ollama_context_max_chars=args.ollama_context_chars,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    db = AgentDB(cfg.resolved_db_path())
    session_id = db.create_session(cfg.package, cfg.serial, cfg.mode)
    device = DeviceController(cfg)

    try:
        print(f"Session: {session_id}")
        print(f"Output: {cfg.output_dir}")
        device.connect()
        device.setup_session()
        engine = TraversalEngine(cfg, device, db, session_id)
        engine.run()
        db.finish_session(session_id, "complete")
        summary = write_reports(db, session_id, cfg.output_dir)
        print(f"Complete. States={summary['states']} Actions={summary['actions']} Coverage={summary['coverage_percent']}%")
        print(f"Report: {cfg.output_dir / 'report.html'}")
        return 0
    except KeyboardInterrupt:
        db.finish_session(session_id, "interrupted")
        write_reports(db, session_id, cfg.output_dir)
        print("Interrupted. Partial report written.", file=sys.stderr)
        return 130
    except DeviceError as exc:
        db.finish_session(session_id, "device_error")
        write_reports(db, session_id, cfg.output_dir)
        print(f"Device error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        db.finish_session(session_id, "error")
        write_reports(db, session_id, cfg.output_dir)
        print(f"Error: {exc!r}", file=sys.stderr)
        return 1
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
