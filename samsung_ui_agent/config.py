from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class AgentConfig:
    package: str
    serial: str | None = None
    output_dir: Path = Path("output/run")
    db_path: Path | None = None
    mode: str = "normal"
    max_depth: int = 3
    max_actions: int = 150
    stable_timeout: float = 5.0
    stable_interval: float = 0.35
    action_delay: float = 0.4
    back_retries: int = 3
    default_input_text: str = "Test"
    auto_grant_permissions: bool = False
    disable_animations: bool = True
    allow_destructive: bool = False
    screenshot_each_action: bool = True
    fingerprint_alias_similarity: float = 0.96
    use_ollama_decider: bool = True
    ollama_model: str = "qwen3:4b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout: float = 12.0
    ollama_max_candidates: int = 20
    ollama_context_max_chars: int = 12000
    ollama_graph_recent_limit: int = 8
    ollama_memory_recent_actions: int = 12
    ollama_disable_after_failure: bool = True
    system_dialog_packages: set[str] = field(
        default_factory=lambda: {
            "android",
            "com.android.permissioncontroller",
            "com.google.android.permissioncontroller",
            "com.android.systemui",
        }
    )
    excluded_packages: set[str] = field(
        default_factory=lambda: {
            "com.samsung.android.adservice",
            "com.samsung.android.app.spage",
            "com.samsung.android.bixby.agent",
            "com.samsung.android.bixby.wakeup",
        }
    )

    def resolved_db_path(self) -> Path:
        return self.db_path or self.output_dir / "session.sqlite"

    @property
    def screenshot_dir(self) -> Path:
        return self.output_dir / "screenshots"
