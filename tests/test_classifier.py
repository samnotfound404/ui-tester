from samsung_ui_agent.engine.classifier import classify_element
from samsung_ui_agent.engine.traversal import TraversalEngine
from samsung_ui_agent.models import Bounds, UIElement


def test_edit_text_gets_type_action():
    field = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.EditText",
        resource_id="pkg:id/name",
        text="",
        content_desc="Name",
        bounds=Bounds(0, 0, 300, 80),
        focusable=True,
    )
    classification = classify_element(field, "Alice")
    assert classification.element_type == "stateful"
    assert classification.action_type == "type_text"
    assert classification.input_value == "Alice"


def test_delete_button_is_destructive():
    button = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.Button",
        resource_id="pkg:id/delete",
        text="Delete",
        content_desc="",
        bounds=Bounds(0, 0, 100, 80),
        clickable=True,
    )
    classification = classify_element(button)
    assert classification.element_type == "destructive"


def test_system_dialog_safety_allows_allow_but_not_deny():
    allow = UIElement(
        index=1,
        package="com.android.permissioncontroller",
        class_name="android.widget.Button",
        resource_id="android:id/button1",
        text="Allow",
        content_desc="",
        bounds=Bounds(0, 0, 100, 80),
        clickable=True,
    )
    deny = UIElement(
        index=2,
        package="com.android.permissioncontroller",
        class_name="android.widget.Button",
        resource_id="android:id/button2",
        text="Don't allow",
        content_desc="",
        bounds=Bounds(100, 0, 200, 80),
        clickable=True,
    )
    assert TraversalEngine.safe_system_dialog_action(allow)
    assert not TraversalEngine.safe_system_dialog_action(deny)
