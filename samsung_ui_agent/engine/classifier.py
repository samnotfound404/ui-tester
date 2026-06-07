from __future__ import annotations

from dataclasses import dataclass

from ..models import UIElement


@dataclass(frozen=True, slots=True)
class Classification:
    element_id: str
    element_type: str
    action_type: str
    reason: str
    input_value: str | None = None


DESTRUCTIVE_WORDS = (
    "delete",
    "remove",
    "erase",
    "format",
    "factory reset",
    "reset all",
    "clear data",
    "clear cache",
    "discard",
    "uninstall",
    "buy",
    "purchase",
    "subscribe",
    "pay",
)


def classify_element(element: UIElement, default_input: str = "Test") -> Classification:
    label = element.label.lower()
    cls = element.class_name.lower()

    if not element.visible_to_user or element.bounds.area == 0:
        return Classification(element.element_id, "dead", "none", "not visible")

    if any(word in label for word in DESTRUCTIVE_WORDS):
        return Classification(element.element_id, "destructive", "tap", "destructive label")

    if not element.enabled:
        return Classification(element.element_id, "conditional", "none", "disabled")

    if "edittext" in cls:
        return Classification(element.element_id, "stateful", "type_text", "text field", default_input)

    if any(token in cls for token in ("switch", "checkbox", "radiobutton", "togglebutton")) or element.checkable:
        return Classification(element.element_id, "stateful", "toggle", "checkable control")

    if "seekbar" in cls:
        return Classification(element.element_id, "stateful", "swipe_right", "seekbar")

    if element.scrollable:
        return Classification(element.element_id, "gesture_only", "swipe_up", "scrollable")

    if element.long_clickable and not element.clickable:
        return Classification(element.element_id, "gesture_only", "long_press", "long-click only")

    if element.clickable or any(token in cls for token in ("button", "textview", "imagebutton")):
        return Classification(element.element_id, "navigational", "tap", "clickable")

    return Classification(element.element_id, "dead", "none", "not interactive")


def classify_elements(elements: list[UIElement], default_input: str = "Test") -> dict[str, Classification]:
    return {element.element_id: classify_element(element, default_input) for element in elements}
