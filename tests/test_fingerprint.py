from samsung_ui_agent.engine.fingerprint import compute_fingerprint, should_alias_fingerprint, structural_tokens
from samsung_ui_agent.models import Bounds, UIElement


def element(text: str, resource_id: str = "pkg:id/label") -> UIElement:
    return UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.TextView",
        resource_id=resource_id,
        text=text,
        content_desc="",
        bounds=Bounds(0, 0, 100, 40),
    )


def test_fingerprint_ignores_clock_text():
    a = compute_fingerprint("pkg/.Main", [element("10:31", "pkg:id/clock")], "portrait", (1080, 2400))
    b = compute_fingerprint("pkg/.Main", [element("10:32", "pkg:id/clock")], "portrait", (1080, 2400))
    assert a == b


def test_fingerprint_keeps_stable_short_button_text():
    one = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.Button",
        resource_id="pkg:id/key",
        text="1",
        content_desc="",
        bounds=Bounds(0, 0, 100, 100),
        clickable=True,
    )
    two = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.Button",
        resource_id="pkg:id/key",
        text="2",
        content_desc="",
        bounds=Bounds(0, 0, 100, 100),
        clickable=True,
    )
    assert compute_fingerprint("pkg/.Main", [one], "portrait", (1080, 2400)) != compute_fingerprint(
        "pkg/.Main", [two], "portrait", (1080, 2400)
    )


def test_fingerprint_ignores_noninteractive_dynamic_content():
    a = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.TextView",
        resource_id="pkg:id/message_summary",
        text="Updated 2 minutes ago",
        content_desc="",
        bounds=Bounds(0, 100, 500, 160),
    )
    b = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.TextView",
        resource_id="pkg:id/message_summary",
        text="Updated 9 minutes ago",
        content_desc="",
        bounds=Bounds(0, 102, 500, 162),
    )
    assert compute_fingerprint("pkg/.Main", [a], "portrait", (1080, 2400)) == compute_fingerprint(
        "pkg/.Main", [b], "portrait", (1080, 2400)
    )


def test_fingerprint_normalizes_mixed_numeric_badges():
    a = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.Button",
        resource_id="pkg:id/inbox",
        text="Inbox 3",
        content_desc="",
        bounds=Bounds(0, 0, 200, 80),
        clickable=True,
    )
    b = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.Button",
        resource_id="pkg:id/inbox",
        text="Inbox 9",
        content_desc="",
        bounds=Bounds(0, 0, 200, 80),
        clickable=True,
    )
    assert compute_fingerprint("pkg/.Main", [a], "portrait", (1080, 2400)) == compute_fingerprint(
        "pkg/.Main", [b], "portrait", (1080, 2400)
    )


def test_fingerprint_does_not_treat_header_as_ad():
    header = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.TextView",
        resource_id="pkg:id/header_title",
        text="Settings",
        content_desc="",
        bounds=Bounds(0, 0, 500, 80),
    )
    changed = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.TextView",
        resource_id="pkg:id/header_title",
        text="Gallery",
        content_desc="",
        bounds=Bounds(0, 0, 500, 80),
    )
    assert compute_fingerprint("pkg/.Main", [header], "portrait", (1080, 2400)) != compute_fingerprint(
        "pkg/.Main", [changed], "portrait", (1080, 2400)
    )


def test_fingerprint_aliases_same_shape_with_dynamic_content():
    stable_button = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.Button",
        resource_id="pkg:id/open",
        text="Open",
        content_desc="",
        bounds=Bounds(0, 0, 200, 80),
        clickable=True,
    )
    count_a = UIElement(
        index=2,
        package="pkg",
        class_name="android.widget.TextView",
        resource_id="pkg:id/result_count",
        text="123 results",
        content_desc="",
        bounds=Bounds(0, 100, 300, 140),
    )
    count_b = UIElement(
        index=2,
        package="pkg",
        class_name="android.widget.TextView",
        resource_id="pkg:id/result_count",
        text="987 results",
        content_desc="",
        bounds=Bounds(0, 102, 300, 142),
    )

    assert should_alias_fingerprint(
        structural_tokens([stable_button, count_a], (1080, 2400)),
        structural_tokens([stable_button, count_b], (1080, 2400)),
    )


def test_fingerprint_alias_does_not_merge_different_stable_titles():
    first = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.TextView",
        resource_id="pkg:id/title",
        text="Photos",
        content_desc="",
        bounds=Bounds(0, 0, 500, 80),
    )
    second = UIElement(
        index=1,
        package="pkg",
        class_name="android.widget.TextView",
        resource_id="pkg:id/title",
        text="Albums",
        content_desc="",
        bounds=Bounds(0, 0, 500, 80),
    )

    assert not should_alias_fingerprint(
        structural_tokens([first], (1080, 2400)),
        structural_tokens([second], (1080, 2400)),
    )
