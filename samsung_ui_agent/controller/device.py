from __future__ import annotations

import re
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

from ..config import AgentConfig
from ..models import UIElement, parse_bool, parse_bounds

try:
    import uiautomator2 as u2
except ImportError:  # pragma: no cover - exercised only without runtime dependency
    u2 = None


class DeviceError(RuntimeError):
    pass


class ADB:
    def __init__(self, serial: str | None = None):
        self.serial = serial

    def run(self, args: Iterable[str], timeout: float = 25.0, check: bool = True) -> str:
        command = ["adb"]
        if self.serial:
            command.extend(["-s", self.serial])
        command.extend(str(arg) for arg in args)
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise DeviceError("adb was not found on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise DeviceError(f"adb command timed out: {' '.join(command)}") from exc
        if check and completed.returncode != 0:
            stderr = completed.stderr.strip()
            raise DeviceError(f"adb command failed ({completed.returncode}): {' '.join(command)}\n{stderr}")
        return completed.stdout.strip()

    def shell(self, args: Iterable[str], timeout: float = 25.0, check: bool = True) -> str:
        return self.run(["shell", *args], timeout=timeout, check=check)


class DeviceController:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.adb = ADB(cfg.serial)
        self.device = None

    def connect(self) -> None:
        if u2 is None:
            raise DeviceError("uiautomator2 is not installed. Run: pip install -r requirements.txt")
        self._verify_adb_device()
        self.device = u2.connect(self.cfg.serial) if self.cfg.serial else u2.connect()
        _ = self.device.info

    def _verify_adb_device(self) -> None:
        output = self.adb.run(["devices"], check=True)
        lines = [line.strip() for line in output.splitlines()[1:] if line.strip()]
        if not lines:
            raise DeviceError("No ADB devices found")
        if not self.cfg.serial and len(lines) > 1:
            raise DeviceError("Multiple ADB devices found. Pass --serial.")
        if self.cfg.serial:
            matches = [line for line in lines if line.split()[0] == self.cfg.serial]
        else:
            matches = lines[:1]
        if not matches:
            raise DeviceError(f"ADB device not found: {self.cfg.serial}")
        status = matches[0].split()[1] if len(matches[0].split()) > 1 else "unknown"
        if status != "device":
            raise DeviceError(f"ADB device is not ready: {matches[0]}")

    def require_device(self):
        if self.device is None:
            raise DeviceError("Device is not connected")
        return self.device

    def setup_session(self) -> None:
        if self.cfg.disable_animations:
            self.disable_animations()
        if self.cfg.auto_grant_permissions:
            self.grant_declared_permissions(self.cfg.package)
        if self.cfg.mode == "first_run":
            self.clear_app_data(self.cfg.package)

    def launch_app(self) -> None:
        self.adb.shell(
            ["monkey", "-p", self.cfg.package, "-c", "android.intent.category.LAUNCHER", "1"],
            timeout=20,
        )

    def force_stop(self, package: str | None = None) -> None:
        self.adb.shell(["am", "force-stop", package or self.cfg.package], timeout=10)

    def clear_app_data(self, package: str | None = None) -> None:
        self.adb.shell(["pm", "clear", package or self.cfg.package], timeout=20)

    def disable_animations(self) -> None:
        for scale in ("window_animation_scale", "transition_animation_scale", "animator_duration_scale"):
            self.adb.shell(["settings", "put", "global", scale, "0"], timeout=10, check=False)

    def restore_animations(self) -> None:
        for scale in ("window_animation_scale", "transition_animation_scale", "animator_duration_scale"):
            self.adb.shell(["settings", "put", "global", scale, "1"], timeout=10, check=False)

    def grant_declared_permissions(self, package: str) -> None:
        output = self.adb.shell(["dumpsys", "package", package], timeout=25, check=False)
        permissions: set[str] = set()
        in_requested = False
        for raw in output.splitlines():
            line = raw.strip()
            if line.startswith("requested permissions:"):
                in_requested = True
                continue
            if in_requested and not line:
                in_requested = False
            if in_requested and line.startswith("android.permission."):
                permissions.add(line)
        for permission in sorted(permissions):
            self.adb.shell(["pm", "grant", package, permission], timeout=10, check=False)

    def current_activity(self) -> str:
        outputs = [
            self.adb.shell(["dumpsys", "window", "windows"], timeout=15, check=False),
            self.adb.shell(["dumpsys", "activity", "activities"], timeout=15, check=False),
        ]
        patterns = (
            re.compile(r"mCurrentFocus=.*?\s([A-Za-z0-9_.$]+/[A-Za-z0-9_.$/]+)"),
            re.compile(r"mFocusedApp=.*?\s([A-Za-z0-9_.$]+/[A-Za-z0-9_.$/]+)"),
            re.compile(r"topResumedActivity=.*?\s([A-Za-z0-9_.$]+/[A-Za-z0-9_.$/]+)"),
            re.compile(r"mResumedActivity:.*?\s([A-Za-z0-9_.$]+/[A-Za-z0-9_.$/]+)"),
        )
        for output in outputs:
            for line in output.splitlines():
                for pattern in patterns:
                    match = pattern.search(line)
                    if match:
                        return match.group(1)
        return "unknown/unknown"

    def is_app_foreground(self) -> bool:
        activity = self.current_activity()
        package = activity.split("/", 1)[0]
        return package == self.cfg.package or package in self.cfg.system_dialog_packages

    def screen_size(self) -> tuple[int, int]:
        device = self.require_device()
        if hasattr(device, "window_size"):
            size = device.window_size()
            return int(size[0]), int(size[1])
        info = device.info
        return int(info.get("displayWidth", 0)), int(info.get("displayHeight", 0))

    def orientation(self) -> str:
        width, height = self.screen_size()
        return "landscape" if width > height else "portrait"

    def dump_elements(self) -> list[UIElement]:
        xml = self.require_device().dump_hierarchy(compressed=False)
        return self._parse_hierarchy(xml)

    def _parse_hierarchy(self, xml: str) -> list[UIElement]:
        try:
            root = ET.fromstring(xml)
        except ET.ParseError as exc:
            raise DeviceError(f"uiautomator hierarchy XML could not be parsed: {exc}") from exc
        elements: list[UIElement] = []
        allowed_system = self.cfg.system_dialog_packages
        for index, node in enumerate(root.iter("node")):
            package = node.attrib.get("package", "")
            if package and package != self.cfg.package and package not in allowed_system:
                continue
            bounds = parse_bounds(node.attrib.get("bounds"))
            if bounds.area == 0:
                continue
            elements.append(
                UIElement(
                    index=index,
                    package=package,
                    class_name=node.attrib.get("class", ""),
                    resource_id=node.attrib.get("resource-id", ""),
                    text=node.attrib.get("text", ""),
                    content_desc=node.attrib.get("content-desc", ""),
                    bounds=bounds,
                    clickable=parse_bool(node.attrib.get("clickable")),
                    long_clickable=parse_bool(node.attrib.get("long-clickable")),
                    checkable=parse_bool(node.attrib.get("checkable")),
                    checked=parse_bool(node.attrib.get("checked")),
                    enabled=parse_bool(node.attrib.get("enabled"), default=True),
                    scrollable=parse_bool(node.attrib.get("scrollable")),
                    focusable=parse_bool(node.attrib.get("focusable")),
                    visible_to_user=parse_bool(node.attrib.get("visible-to-user"), default=True),
                )
            )
        return elements

    def wait_for_ui_stable(self) -> bool:
        deadline = time.monotonic() + self.cfg.stable_timeout
        previous: tuple[tuple[str, tuple[int, int, int, int]], ...] | None = None
        while time.monotonic() < deadline:
            try:
                signature = tuple(
                    sorted((element.resource_id or element.class_name, element.bounds.as_tuple()) for element in self.dump_elements())
                )
            except DeviceError:
                signature = None
            if previous is not None and signature == previous:
                return True
            previous = signature
            time.sleep(self.cfg.stable_interval)
        return False

    def screenshot(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.require_device().screenshot(str(path))

    def press_back(self) -> None:
        self.adb.shell(["input", "keyevent", "KEYCODE_BACK"], timeout=10, check=False)
        time.sleep(self.cfg.action_delay)

    def tap(self, element: UIElement) -> None:
        x, y = element.bounds.center
        self.require_device().click(x, y)
        time.sleep(self.cfg.action_delay)

    def long_press(self, element: UIElement, seconds: float = 1.0) -> None:
        x, y = element.bounds.center
        self.require_device().long_click(x, y, duration=seconds)
        time.sleep(self.cfg.action_delay)

    def type_text(self, element: UIElement, value: str) -> None:
        self.tap(element)
        device = self.require_device()
        try:
            device.clear_text()
        except Exception:
            pass
        device.send_keys(value, clear=True)
        time.sleep(self.cfg.action_delay)

    def swipe(self, action_type: str, element: UIElement | None = None) -> bool:
        width, height = self.screen_size()
        if element and element.bounds.area:
            left, top, right, bottom = element.bounds.as_tuple()
            x1 = min(max((left + right) // 2, 20), width - 20)
            y1 = min(max((top + bottom) // 2, 80), height - 80)
        else:
            x1, y1 = width // 2, height // 2

        if action_type == "swipe_up":
            start = (x1, min(height - 90, max(y1 + height // 4, 90)))
            end = (x1, max(90, start[1] - height // 2))
        elif action_type == "swipe_down":
            start = (x1, max(90, min(y1 - height // 4, height - 90)))
            end = (x1, min(height - 90, start[1] + height // 2))
        elif action_type == "swipe_left":
            start = (min(width - 60, max(x1 + width // 4, 40)), y1)
            end = (max(40, start[0] - width // 2), y1)
        elif action_type == "swipe_right":
            start = (max(40, min(x1 - width // 4, width - 60)), y1)
            end = (min(width - 60, start[0] + width // 2), y1)
        else:
            raise DeviceError(f"Unsupported swipe action: {action_type}")

        if not self._safe_swipe_start(start[0], start[1], width, height):
            return False
        self.require_device().swipe(start[0], start[1], end[0], end[1], duration=0.25)
        time.sleep(self.cfg.action_delay)
        return True

    def reverse_swipe(self, action_type: str, element: UIElement | None = None) -> bool:
        reverse = {
            "swipe_up": "swipe_down",
            "swipe_down": "swipe_up",
            "swipe_left": "swipe_right",
            "swipe_right": "swipe_left",
        }.get(action_type)
        if not reverse:
            return False
        return self.swipe(reverse, element)

    def perform_action(self, element: UIElement, action_type: str, value: str | None = None) -> bool:
        if action_type in {"tap", "toggle", "select_option"}:
            self.tap(element)
            return True
        if action_type == "long_press":
            self.long_press(element)
            return True
        if action_type == "type_text":
            self.type_text(element, value or self.cfg.default_input_text)
            return True
        if action_type in {"swipe_up", "swipe_down", "swipe_left", "swipe_right"}:
            return self.swipe(action_type, element)
        return False

    @staticmethod
    def _safe_swipe_start(x: int, y: int, width: int, height: int) -> bool:
        if y < 60:
            return False
        if y > height - 60:
            return False
        if x > width - 40:
            return False
        return True
