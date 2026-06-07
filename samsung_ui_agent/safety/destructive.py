from __future__ import annotations

import re

from ..models import UIElement


DESTRUCTIVE_LABEL_RE = re.compile(
    r"\b("
    r"delete|remove|erase|format|factory\s+reset|reset\s+all|clear\s+(data|cache|storage)|"
    r"discard|uninstall|disable|stop|force\s+stop|buy|purchase|subscribe|pay|checkout|"
    r"send\s+money|transfer|wipe"
    r")\b",
    re.IGNORECASE,
)

SAFE_NEGATIVE_LABEL_RE = re.compile(r"\b(cancel|keep|no|not now|later|close|dismiss|back)\b", re.IGNORECASE)

DESTRUCTIVE_ACTIVITY_PARTS = (
    "factoryreset",
    "factory_reset",
    "reset",
    "payment",
    "purchase",
    "checkout",
    "billing",
    "subscription",
)


def is_destructive_label(label: str) -> bool:
    if not label:
        return False
    if SAFE_NEGATIVE_LABEL_RE.search(label):
        return False
    return bool(DESTRUCTIVE_LABEL_RE.search(label))


def block_reason(element: UIElement, activity: str | None = None) -> str | None:
    lowered_activity = (activity or "").lower()
    if any(part in lowered_activity for part in DESTRUCTIVE_ACTIVITY_PARTS):
        return "destructive_activity"
    if is_destructive_label(element.label):
        return "destructive_label"
    return None
