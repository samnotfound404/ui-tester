from samsung_ui_agent.safety.destructive import block_reason, is_destructive_label
from samsung_ui_agent.models import Bounds, UIElement


def make_element(text: str) -> UIElement:
    return UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.Button",
        resource_id="pkg:id/button",
        text=text,
        content_desc="",
        bounds=Bounds(0, 0, 100, 40),
        clickable=True,
    )


def test_destructive_labels_are_blocked():
    assert is_destructive_label("Delete photo")
    assert block_reason(make_element("Factory reset"), "pkg/.Main") == "destructive_label"


def test_negative_dialog_labels_are_not_blocked():
    assert not is_destructive_label("Cancel")
    assert block_reason(make_element("Keep file"), "pkg/.Dialog") is None
