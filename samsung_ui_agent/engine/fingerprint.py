from __future__ import annotations

import hashlib
import json
import re

from ..models import Bounds, UIElement


DYNAMIC_ID_PARTS = (
    "ads",
    "badge",
    "battery",
    "clock",
    "count",
    "date",
    "progress",
    "time",
    "timestamp",
)

SEMANTIC_STATIC_ID_PARTS = (
    "action_bar",
    "appbar",
    "heading",
    "menu",
    "subtitle",
    "tab",
    "title",
    "toolbar",
)

VOLATILE_TEXT_ID_PARTS = (
    "amount",
    "badge",
    "count",
    "date",
    "duration",
    "price",
    "progress",
    "size",
    "summary",
    "time",
    "timestamp",
    "value",
)

_TIME_RE = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?(\s?[AP]M)?$", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(\d{1,2}[/-]\d{1,2}([/-]\d{2,4})?|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b")
_LONG_NUMBER_RE = re.compile(r"^\d{3,}$")
_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_HEX_RE = re.compile(r"\b[0-9a-f]{10,}\b", re.IGNORECASE)
_URL_RE = re.compile(r"\b(https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b\S+@\S+\.\S+\b")
_PERCENT_RE = re.compile(r"^\d+(\.\d+)?%$")
_SIZE_RE = re.compile(r"^\d+(\.\d+)?\s?(b|kb|mb|gb|tb)$", re.IGNORECASE)
_CURRENCY_RE = re.compile(r"^([$₹€£]\s?\d+|\d+\s?([$₹€£]|usd|inr|eur|gbp))", re.IGNORECASE)
_RELATIVE_TIME_RE = re.compile(r"\b(just now|\d+\s?(sec|second|min|minute|hour|day|week|month|year)s?\s+ago)\b", re.IGNORECASE)
_MIXED_NUMBER_RE = re.compile(r"(?<=\D)\d+|\d+(?=\D)")
_DYNAMIC_ID_SUFFIX_RE = re.compile(r"(^|_)(\d{4,}|[0-9a-f]{8,})(_|$)", re.IGNORECASE)


def compute_fingerprint(
    activity: str,
    elements: list[UIElement],
    orientation: str,
    screen_size: tuple[int, int] | None = None,
    salt: str | None = None,
) -> str:
    return fingerprint_from_tokens(activity, structural_tokens(elements, screen_size), orientation, salt)


def fingerprint_from_tokens(
    activity: str,
    tokens: list[dict[str, object]],
    orientation: str,
    salt: str | None = None,
) -> str:
    payload = {
        "activity": activity or "unknown",
        "orientation": orientation or "unknown",
        "salt": salt or "",
        "tokens": tokens,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def structural_tokens(elements: list[UIElement], screen_size: tuple[int, int] | None = None) -> list[dict[str, object]]:
    tokens: list[dict[str, object]] = []
    for element in elements:
        if not element.visible_to_user or element.bounds.area == 0:
            continue
        if _looks_dynamic_id(element.resource_id):
            continue
        text = _stable_element_text(element)
        desc = _stable_element_desc(element)
        tokens.append(
            {
                "class": _short_class(element.class_name),
                "rid": _normalize_resource_id(element.resource_id),
                "desc": desc,
                "text": text,
                "clickable": element.clickable,
                "checkable": element.checkable,
                "scrollable": element.scrollable,
                "enabled": element.enabled,
                "bounds": _bucket_bounds(element.bounds, screen_size),
            }
        )
    return sorted(tokens, key=lambda item: json.dumps(item, sort_keys=True))


def should_alias_fingerprint(
    current_tokens: list[dict[str, object]],
    known_tokens: list[dict[str, object]],
    min_shape_similarity: float = 0.96,
    min_label_similarity: float = 0.85,
) -> bool:
    shape_similarity = _jaccard(_shape_set(current_tokens), _shape_set(known_tokens))
    if shape_similarity < min_shape_similarity:
        return False
    current_labels = _label_set(current_tokens)
    known_labels = _label_set(known_tokens)
    if not current_labels and not known_labels:
        return True
    return _jaccard(current_labels, known_labels) >= min_label_similarity


def _short_class(class_name: str) -> str:
    return (class_name or "").rsplit(".", 1)[-1]


def _normalize_resource_id(resource_id: str) -> str:
    if not resource_id:
        return ""
    return resource_id.rsplit("/", 1)[-1].lower()


def _looks_dynamic_id(resource_id: str) -> bool:
    normalized = _normalize_resource_id(resource_id)
    if not normalized:
        return False
    tokens = _resource_id_tokens(normalized)
    if "ad" in tokens or "sponsored" in tokens or "promo" in tokens:
        return True
    if _DYNAMIC_ID_SUFFIX_RE.search(normalized):
        return True
    return any(part in tokens for part in DYNAMIC_ID_PARTS)


def _resource_id_tokens(resource_id: str) -> set[str]:
    return {token for token in re.split(r"[^a-zA-Z0-9]+", resource_id.lower()) if token}


def _stable_element_text(element: UIElement) -> str:
    resource_id = _normalize_resource_id(element.resource_id)
    tokens = _resource_id_tokens(resource_id)
    text = element.text or ""
    if any(part in tokens for part in VOLATILE_TEXT_ID_PARTS):
        return ""
    if not element.is_interactive and not any(part in resource_id for part in SEMANTIC_STATIC_ID_PARTS):
        return ""
    return _stable_text(text)


def _stable_element_desc(element: UIElement) -> str:
    resource_id = _normalize_resource_id(element.resource_id)
    tokens = _resource_id_tokens(resource_id)
    desc = element.content_desc or ""
    if any(part in tokens for part in VOLATILE_TEXT_ID_PARTS):
        return ""
    if not element.is_interactive and not any(part in resource_id for part in SEMANTIC_STATIC_ID_PARTS):
        return ""
    return _stable_text(desc)


def _stable_text(value: str) -> str:
    text = " ".join((value or "").split()).strip()
    if not text:
        return ""
    if _is_volatile_text(text):
        return ""
    if len(text) > 64:
        return ""
    normalized = text.lower()
    if re.search(r"[a-zA-Z]", normalized) and re.search(r"\d", normalized):
        normalized = _MIXED_NUMBER_RE.sub("#", normalized)
    return normalized


def _is_volatile_text(text: str) -> bool:
    if _TIME_RE.match(text) or _DATE_RE.search(text):
        return True
    if _LONG_NUMBER_RE.match(text):
        return True
    if _UUID_RE.search(text) or _HEX_RE.search(text):
        return True
    if _URL_RE.search(text) or _EMAIL_RE.search(text):
        return True
    if _PERCENT_RE.match(text) or _SIZE_RE.match(text) or _CURRENCY_RE.match(text):
        return True
    if _RELATIVE_TIME_RE.search(text):
        return True
    return False


def _bucket_bounds(bounds: Bounds, screen_size: tuple[int, int] | None) -> tuple[int, int, int, int]:
    if not screen_size:
        return tuple(round(v / 8) * 8 for v in bounds.as_tuple())
    width, height = screen_size
    width = max(width, 1)
    height = max(height, 1)
    left, top, right, bottom = bounds.as_tuple()
    return (
        _bucket_percent(left, width),
        _bucket_percent(top, height),
        _bucket_percent(right, width),
        _bucket_percent(bottom, height),
    )


def _bucket_percent(value: int, dimension: int) -> int:
    percent = round((value / dimension) * 100)
    return round(percent / 2) * 2


def _shape_set(tokens: list[dict[str, object]]) -> set[str]:
    shapes: set[str] = set()
    for token in tokens:
        shape = {
            key: value
            for key, value in token.items()
            if key not in {"text", "desc"}
        }
        shapes.add(json.dumps(shape, sort_keys=True, separators=(",", ":")))
    return shapes


def _label_set(tokens: list[dict[str, object]]) -> set[str]:
    labels: set[str] = set()
    for token in tokens:
        for key in ("text", "desc"):
            value = str(token.get(key) or "")
            if value:
                labels.add(value)
    return labels


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)
