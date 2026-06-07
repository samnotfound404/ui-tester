# Samsung App UI Testing Agent — Complete Implementation Specification

> **Purpose:** Autonomous, exhaustive UI testing of Samsung Android apps.
> Covers every interactive element across every reachable screen — exactly once.
> Handles all known anomalies, loop failure modes, and Samsung-specific quirks.
>
> **Stack:** Python 3.11+ · uiautomator2 · OpenCV · Ollama (llama3.2:3b) · NetworkX · SQLite
>
> **Guarantee:** Every `(screen, element, action)` triple is attempted exactly once.
> No infinite loops. No missed elements. Quantified coverage report at the end.

---

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [Architecture — Three Layers](#2-architecture--three-layers)
3. [Layer 1 — Device Controller](#3-layer-1--device-controller)
4. [Layer 2 — Traversal Engine](#4-layer-2--traversal-engine)
5. [Layer 3 — LLM Oracle](#5-layer-3--llm-oracle)
6. [State Fingerprinting](#6-state-fingerprinting)
7. [Element Harvest Pass](#7-element-harvest-pass)
8. [Element Classification System](#8-element-classification-system)
9. [Action Execution Protocols](#9-action-execution-protocols)
10. [Loop Prevention — Five Mechanisms](#10-loop-prevention--five-mechanisms)
11. [Failure Mode Catalogue & Handlers](#11-failure-mode-catalogue--handlers)
12. [Samsung-Specific Anomaly Handlers](#12-samsung-specific-anomaly-handlers)
13. [Destructive Action Guard](#13-destructive-action-guard)
14. [Checkpoint & Rollback System](#14-checkpoint--rollback-system)
15. [SQLite Persistence Schema](#15-sqlite-persistence-schema)
16. [Coverage Reporter](#16-coverage-reporter)
17. [Session Lifecycle](#17-session-lifecycle)
18. [Configuration Reference](#18-configuration-reference)
19. [Master Decision Tree](#19-master-decision-tree)
20. [LLM Prompt Templates](#20-llm-prompt-templates)
21. [Known Samsung App Quirks](#21-known-samsung-app-quirks)
22. [Dependencies & Setup](#22-dependencies--setup)

---

## 1. Project Structure

```
samsung_ui_agent/
│
├── main.py                        # Entry point — session lifecycle + CLI
├── config.py                      # All tunables in one place
│
├── controller/
│   ├── __init__.py
│   ├── device.py                  # uiautomator2 wrapper + ADB helpers
│   ├── gestures.py                # Swipe, pinch, drag, long-press
│   └── screenshot.py              # Capture, diff, crop utilities
│
├── engine/
│   ├── __init__.py
│   ├── traversal.py               # BFS frontier + action queue — the main loop
│   ├── fingerprint.py             # State identity hashing
│   ├── harvest.py                 # Scroll-aware element collection
│   └── graph.py                   # NetworkX state graph + serialization
│
├── oracle/
│   ├── __init__.py
│   ├── llm.py                     # Ollama API client (llama3.2:3b)
│   ├── classifier.py              # Element type + action type classification
│   ├── anomaly.py                 # Post-action anomaly detection + recovery
│   └── prompts.py                 # All prompt templates (Section 20)
│
├── handlers/
│   ├── __init__.py
│   ├── stateful.py                # Calculator-class reset → act → reset sequences
│   ├── destructive.py             # Hard blocklist + checkpoint-guarded execution
│   ├── navigation.py              # Back-nav, path replay, deeplink, exit recovery
│   ├── temporal.py                # Loading waits, animation waits, DND setup
│   └── samsung.py                 # Bixby, Edge panel, Knox, DeX, One UI quirks
│
├── persistence/
│   ├── __init__.py
│   ├── db.py                      # SQLite connection + schema migrations
│   └── checkpoint.py              # State snapshot / rollback for destructive actions
│
├── reporter/
│   ├── __init__.py
│   ├── coverage.py                # Coverage % calculation from DB
│   └── report.py                  # HTML + JSON report generation
│
├── seeds/
│   └── seed_states.json           # Pre-configured prerequisite entry points
│
└── tests/
    ├── test_fingerprint.py        # Unit tests — fingerprint stability
    ├── test_harvest.py            # Unit tests — scroll dedup logic
    └── test_destructive.py        # Unit tests — blocklist enforcement
```

**Implementation order:** Build in the sequence listed in this document.
Layer 1 → Layer 2 → Layer 3 → Handlers → Persistence → Reporter.
Each layer only depends on layers above it in that list.

---

## 2. Architecture — Three Layers

The agent is three cooperating layers. The traversal engine is the sole
controller. The LLM is called only at bounded decision points — it never
drives navigation or decides which state to visit next.

```
┌──────────────────────────────────────────────────────────────────┐
│  LAYER 3 — LLM Oracle (llama3.2:3b via Ollama)                   │
│                                                                    │
│  • Classifies element types and correct action types              │
│  • Detects Samsung-specific visual anomalies from screenshots     │
│  • Identifies reset mechanisms for stateful elements              │
│  • Determines preconditions for disabled (conditional) elements   │
│  • Resolves semantic ambiguity between structurally similar states│
└──────────────────────┬───────────────────────────────────────────┘
                       │ called at decision points only
┌──────────────────────▼───────────────────────────────────────────┐
│  LAYER 2 — Traversal Engine                                       │
│                                                                    │
│  • Owns the BFS frontier and visited-state set                    │
│  • Enforces (state, element, action) triple deduplication         │
│  • Enforces all five loop-prevention mechanisms                   │
│  • Manages state graph (NetworkX)                                 │
│  • Writes all decisions to SQLite (crash-safe resume)             │
└──────────────────────┬───────────────────────────────────────────┘
                       │ issues commands only
┌──────────────────────▼───────────────────────────────────────────┐
│  LAYER 1 — Device Controller                                      │
│                                                                    │
│  • uiautomator2 element tree enumeration                          │
│  • All gesture execution (tap, swipe, pinch, drag, type)         │
│  • ADB shell commands (app launch, key events, DND, animations)  │
│  • Screenshot capture and pixel-level comparison                  │
└──────────────────────────────────────────────────────────────────┘
```

**Key invariant:** The traversal engine guarantees termination. The LLM
influences *what action* is taken on an element. It can never bypass the
`(state, element, action)` deduplication check, the depth limit, or the
destructive-action blocklist. Those are enforced in deterministic Python code.

---
## 3. Layer 1 — Device Controller

### `controller/device.py`

Wraps every uiautomator2 call with retry logic and normalizes errors.
All other modules call this — never call uiautomator2 directly.

```python
import uiautomator2 as u2
import subprocess, time

# ── Connection ────────────────────────────────────────────────────────────────

def connect(serial: str) -> u2.Device:
    """
    Connect to ADB device by serial (e.g. 'emulator-5554' or '192.168.1.x:5555').
    Raises DeviceConnectionError if device is not found or not authorized.
    """

def get_element_tree(device: u2.Device) -> list[dict]:
    """
    Dump full accessibility tree. Return flat list of dicts, one per node.
    Each dict contains:
      resource_id, content_desc, class_name, text, package,
      bounds (dict: left/top/right/bottom), clickable, long_clickable,
      checkable, checked, enabled, scrollable, focusable, visible_to_user
    Filter rules (apply before returning):
      - Include only nodes where package == TARGET_PACKAGE
        OR package in SYSTEM_DIALOG_PACKAGES (permission dialogs, etc.)
      - Exclude nodes with zero-area bounds (right==left or bottom==top)
    """

def get_current_activity(device: u2.Device) -> str:
    """
    Returns 'com.package.name/.ActivityClass' string.
    Uses: adb shell dumpsys activity activities | grep mResumedActivity
    Parse the output to extract package + activity class.
    """

def get_orientation(device: u2.Device) -> str:
    """Return 'portrait' or 'landscape' from device.orientation."""

def get_screen_size(device: u2.Device) -> tuple[int, int]:
    """Return (width_px, height_px)."""

def wait_for_ui_stable(device: u2.Device,
                        timeout: float = 5.0,
                        poll_interval: float = 0.3) -> bool:
    """
    Poll element tree every poll_interval seconds.
    Return True when two consecutive snapshots are structurally identical.
    'Structurally identical' = same set of (resource_id, bounds) pairs.
    Return False if timeout exceeded — caller treats this as anomaly.
    Call this after EVERY navigation action before fingerprinting.
    """

def get_window_mode(device: u2.Device) -> str:
    """
    Returns 'single', 'split', or 'freeform'.
    Parse: adb shell dumpsys window windows | grep -E 'taskId|mDisplayId'
    'split' if two tasks share the display. 'freeform' if DeX/windowed mode.
    """

# ── App control ───────────────────────────────────────────────────────────────

def launch_app(device: u2.Device, package: str) -> None:
    """adb shell monkey -p {package} -c android.intent.category.LAUNCHER 1"""

def force_stop(device: u2.Device, package: str) -> None:
    """adb shell am force-stop {package}"""

def clear_app_data(device: u2.Device, package: str) -> None:
    """
    adb shell pm clear {package}
    Used only for first-run test pass (config.TEST_MODE == 'first_run').
    WARNING: irreversible — wipes all app data. Never call mid-session.
    """

def is_app_foreground(device: u2.Device, package: str) -> bool:
    """
    Check that TARGET_PACKAGE is the foreground app.
    Uses get_current_activity() and checks if package prefix matches.
    Called after every action as part of post-action anomaly detection.
    """

def launch_deeplink(device: u2.Device, package: str, uri: str) -> None:
    """adb shell am start -a android.intent.action.VIEW -d {uri} {package}"""

# ── System state ─────────────────────────────────────────────────────────────

def set_dnd(device: u2.Device, enabled: bool) -> None:
    """
    Toggle Do Not Disturb via ADB notification manager.
    enabled=True  → adb shell cmd notification set_dnd on
    enabled=False → adb shell cmd notification set_dnd off
    """

def set_orientation_lock(device: u2.Device, locked: bool, orientation: str = 'portrait') -> None:
    """
    Lock or unlock screen orientation.
    locked=True  → adb shell content insert --uri content://settings/system
                     --bind name:s:accelerometer_rotation --bind value:i:0
    Then force portrait: adb shell content insert ... user_rotation value:i:0
    locked=False → restore accelerometer_rotation to 1
    """

def disable_animations(device: u2.Device) -> None:
    """
    Set all animation scales to 0 for faster, more deterministic testing.
    adb shell settings put global window_animation_scale 0
    adb shell settings put global transition_animation_scale 0
    adb shell settings put global animator_duration_scale 0
    """

def restore_animations(device: u2.Device) -> None:
    """Restore all animation scales to 1 (original value)."""

def send_keyevent(device: u2.Device, keycode: str) -> None:
    """adb shell input keyevent {keycode}  (e.g. KEYCODE_BACK, KEYCODE_VOLUME_DOWN)"""

def press_back(device: u2.Device) -> None:
    """send_keyevent(device, 'KEYCODE_BACK')"""

def press_home(device: u2.Device) -> None:
    """send_keyevent(device, 'KEYCODE_HOME')"""

def grant_all_permissions(device: u2.Device, package: str) -> None:
    """
    Grant all dangerous permissions declared in the app manifest.
    adb shell pm grant {package} android.permission.*
    Run for: CAMERA, RECORD_AUDIO, READ_CONTACTS, WRITE_CONTACTS,
             ACCESS_FINE_LOCATION, ACCESS_COARSE_LOCATION, READ_EXTERNAL_STORAGE,
             WRITE_EXTERNAL_STORAGE, READ_CALL_LOG, READ_MEDIA_IMAGES,
             READ_MEDIA_VIDEO, ACTIVITY_RECOGNITION, BODY_SENSORS
    Ignore 'Exception occurred' for permissions the app doesn't declare.
    """
```

### `controller/gestures.py`

All gesture coordinates are absolute screen pixels.

```python
# All functions accept device: u2.Device as first argument.

def tap(device, x: int, y: int) -> None:
    """device.click(x, y) with ACTION_DELAY_MS pause after."""

def long_press(device, x: int, y: int, duration_ms: int = 1000) -> None:
    """device.long_click(x, y, duration=duration_ms/1000)"""

def swipe(device, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
    """device.swipe(x1, y1, x2, y2, duration=duration_ms/1000)"""

def swipe_safe(device, x1: int, y1: int, x2: int, y2: int,
               screen_height: int, screen_width: int,
               duration_ms: int = 300) -> bool:
    """
    Guard before any swipe:
    - Reject if y1 < SWIPE_TOP_MARGIN (would pull down notification panel)
    - Reject if y1 > screen_height - SWIPE_BOTTOM_MARGIN (nav gesture)
    - Reject if x1 > screen_width - SWIPE_RIGHT_MARGIN (would open Edge panel)
    Returns False if rejected (caller logs 'swipe_rejected_safe_zone').
    Returns True and executes if safe.
    """

def pinch_in(device, cx: int, cy: int, radius: int) -> None:
    """
    Simulate a two-finger pinch-in (zoom out).
    Use device.touch.start() / device.touch.move() / device.touch.stop()
    for multi-touch. Start both fingers at (cx±radius, cy), move to center.
    """

def pinch_out(device, cx: int, cy: int, radius: int) -> None:
    """Reverse of pinch_in: fingers start at center, expand to (cx±radius, cy)."""

def drag(device, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 500) -> None:
    """
    Long-press at (x1, y1), then drag to (x2, y2).
    device.drag(x1, y1, x2, y2, duration=duration_ms/1000)
    Used for: drag-to-reorder list items, home screen widget move.
    """

def scroll_down_in_container(device, container_bounds: dict,
                               duration_ms: int = 400) -> None:
    """
    Swipe upward within container bounds (scroll content down).
    Start: (cx, bottom - 50px)
    End:   (cx, top + 50px)
    where cx = (left + right) // 2
    Uses swipe_safe() — will not trigger if near screen edges.
    """

def scroll_to_top_of_container(device, container_bounds: dict) -> None:
    """
    Swipe downward within container until scroll position stops changing.
    Repeat up to MAX_SCROLL_PAGES times or until no new elements appear.
    """

def type_text(device, element_bounds: dict, text: str) -> None:
    """
    1. tap(element center)
    2. Wait 300ms for keyboard to open
    3. device.clear_text()       — clear existing value
    4. device.send_keys(text)    — type new value
    5. press_back(device)        — dismiss soft keyboard
    6. wait_for_ui_stable(device)
    """
```

### `controller/screenshot.py`

```python
from PIL import Image
import imagehash  # perceptual hash for fast image comparison

def capture(device) -> Image.Image:
    """device.screenshot() → PIL Image (RGB)."""

def capture_and_save(device, path: str) -> Image.Image:
    """Capture and write to disk at path. Returns PIL Image."""

def crop_element(image: Image.Image, bounds: dict) -> Image.Image:
    """Crop image to element bounds dict {left, top, right, bottom}."""

def images_are_identical(img1: Image.Image, img2: Image.Image,
                          threshold: float = 0.97) -> bool:
    """
    Compare using perceptual hash (pHash).
    hash1 = imagehash.phash(img1)
    hash2 = imagehash.phash(img2)
    similarity = 1 - (hash1 - hash2) / len(hash1.hash) ** 2
    Return True if similarity >= threshold.
    Used to detect no-op actions (element clicked, screen unchanged).
    """

def pixel_diff_ratio(img1: Image.Image, img2: Image.Image) -> float:
    """Return fraction of pixels that differ. 0.0 = identical, 1.0 = completely different."""
```

---

## 4. Layer 2 — Traversal Engine

### `engine/traversal.py`

This is the central control loop. Every other module is a helper called from here.
Implement this class fully before writing any other module.

```python
from collections import deque
from engine.fingerprint import compute_fingerprint
from engine.harvest import HarvestPass
from engine.graph import StateGraph
from oracle.classifier import classify_elements
from oracle.anomaly import detect_anomaly, handle_anomaly
from handlers import stateful, destructive, navigation, temporal, samsung
from persistence.db import SQLiteDB
from persistence.checkpoint import Checkpoint
import config, logging

log = logging.getLogger(__name__)

class TraversalEngine:

    def __init__(self, device, db: SQLiteDB, graph: StateGraph, cfg):
        self.device = device
        self.db = db
        self.graph = graph
        self.cfg = cfg
        self.frontier: deque[str] = deque()        # BFS queue of state fingerprints
        self.visited: set[str] = set()             # States fully explored this session
        self.action_budget: int = cfg.MAX_TOTAL_ACTIONS
        self.harvesting_mode: bool = False          # Suppresses state registration during scroll

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        """
        BFS loop. Runs until frontier empty, budget exhausted, or KeyboardInterrupt.
        """
        while self.frontier and self.action_budget > 0:
            state_fp = self.frontier.popleft()
            if state_fp in self.visited:
                continue
            if self.db.get_frontier_add_count(state_fp) > self.cfg.FLAP_THRESHOLD:
                self.db.mark_state_status(state_fp, 'flapping')
                log.warning(f"[FLAP] State {state_fp} blacklisted (added to frontier too many times)")
                continue
            success = self.explore_state(state_fp)
            if success:
                self.visited.add(state_fp)
                self.db.mark_state_status(state_fp, 'explored')

        if self.action_budget <= 0:
            log.error("[BUDGET] Action budget exhausted. Generating partial coverage report.")

    # ── State exploration ─────────────────────────────────────────────────────

    def explore_state(self, state_fp: str) -> bool:
        """
        Fully explore one state: harvest all elements, classify, execute actions.
        Returns True if state was successfully explored, False if navigation failed.
        """
        # Step 1: Navigate to this state
        if not navigation.navigate_to_state(self.device, state_fp, self.graph, self.db):
            self.db.mark_state_status(state_fp, 'unreachable')
            log.error(f"[NAV] Could not navigate to {state_fp} — marking unreachable")
            return False

        temporal.wait_for_animation(self.device)

        # Step 2: Harvest all elements (scroll-aware)
        screen_w, screen_h = self.device.window_size()
        harvester = HarvestPass(self.cfg)
        elements = harvester.run(self.device, screen_w, screen_h)
        self.db.upsert_elements(state_fp, elements)

        # Step 3: Classify all elements via LLM (batched)
        screenshot = self.device.screenshot()  # PIL Image
        classifications = classify_elements(elements, screenshot, self.cfg)

        # Step 4: Build and execute action queue
        for element, cls in zip(elements, classifications):
            self._process_element(state_fp, element, cls)

        return True

    # ── Element processing ────────────────────────────────────────────────────

    def _process_element(self, state_fp: str, element: dict, cls: dict) -> None:
        """
        Run the master decision tree (Section 19) for one element.
        All checks happen here before any action is executed.
        """
        from handlers.destructive import is_blocklisted
        element_id = self._get_element_id(element)
        action_type = cls['action_type']
        triple_key = f"{state_fp}::{element_id}::{action_type}"

        # ── Pre-flight checks (deterministic — no LLM) ────────────────────────

        if self.db.triple_is_done(triple_key):
            return  # Already covered — guaranteed by deduplication

        if element.get('package') in self.cfg.EXCLUDED_PACKAGES:
            self.db.mark_triple(triple_key, 'excluded_package')
            return

        activity = self.db.get_state_activity(state_fp)
        if is_blocklisted(element, activity):
            self.db.mark_triple(triple_key, 'blocklisted')
            log.warning(f"[BLOCK] Blocklisted: {element.get('text','')[:40]}")
            return

        if not self._element_is_visible(element):
            self.db.mark_triple(triple_key, 'invisible')
            return

        depth = self.graph.get_depth(state_fp)
        if depth >= self.cfg.MAX_DEPTH:
            self.db.mark_triple(triple_key, 'depth_exceeded')
            return

        self.action_budget -= 1
        if self.action_budget <= 0:
            return

        # ── Route by element type ─────────────────────────────────────────────

        elem_type = cls['element_type']

        if elem_type == 'stateful':
            stateful.execute_stateful_sequence(
                self.device, element, cls, self.db, self.cfg)
            self.db.mark_triple(triple_key, 'done')
            return

        if elem_type == 'destructive':
            chk = Checkpoint()
            chk_id = chk.save(state_fp, self.graph.get_path_to_root(state_fp),
                               element, self.device, self.db)
            destructive.execute_with_guard(
                self.device, element, action_type, cls, self.db, chk, chk_id, self.cfg)
            self.db.mark_triple(triple_key, 'done')
            return

        if elem_type == 'conditional':
            fulfilled = self._fulfill_precondition(element, cls, state_fp)
            if not fulfilled:
                self.db.mark_triple(triple_key, 'skipped_precondition')
                return

        if elem_type in ('dead', 'auth_gate'):
            self.db.mark_triple(triple_key, elem_type)
            return

        # ── Standard navigation action ────────────────────────────────────────
        new_fp = self.execute_action(state_fp, element, action_type, triple_key)
        if new_fp and new_fp not in self.visited:
            self.frontier.append(new_fp)
            self.db.increment_frontier_count(new_fp)

    def execute_action(self, state_fp: str, element: dict,
                        action_type: str, triple_key: str) -> str | None:
        """
        Execute one action. Handle post-action anomalies. Fingerprint result.
        Returns new state fingerprint if a new state was reached, else None.
        Marks triple DONE in DB before returning.
        """
        before_screenshot = self.device.screenshot()
        before_tree = self.device.dump_hierarchy()  # raw XML for anomaly detection

        # Execute gesture
        self._execute_gesture(element, action_type)

        # Wait for UI to settle
        temporal.wait_for_animation(self.device)
        temporal.wait_for_ui_stable_wrapper(self.device, self.cfg)

        after_screenshot = self.device.screenshot()
        after_tree = self.device.dump_hierarchy()

        # ── Post-action checks ────────────────────────────────────────────────

        # App still running?
        if not self.device.is_app_foreground(self.cfg.TARGET_PACKAGE):
            navigation.handle_exit_app(self.device, self.cfg.TARGET_PACKAGE)
            self.db.mark_triple(triple_key, 'app_exit')
            return None

        # Anomaly detection
        anomaly = detect_anomaly(before_screenshot, after_screenshot,
                                  before_tree, after_tree, self.device, self.cfg)
        if anomaly != 'none':
            recovered = handle_anomaly(anomaly, self.device, self.db, self.cfg)
            if not recovered:
                self.db.mark_triple(triple_key, f'anomaly_{anomaly}')
                return None
            # Re-capture after recovery
            after_screenshot = self.device.screenshot()

        # No-op check
        if screenshot.images_are_identical(before_screenshot, after_screenshot):
            self.db.mark_triple(triple_key, 'no_op')
            return None

        # Fingerprint new state
        activity = self.device.get_current_activity()
        orientation = self.device.get_orientation()
        new_tree = self.device.get_element_tree()
        new_fp = compute_fingerprint(activity, new_tree, orientation)

        self.db.mark_triple(triple_key, 'done')

        if new_fp == state_fp:
            # Cycle — same screen
            self.graph.add_transition(state_fp, new_fp, element, action_type, is_cycle=True)
            return None

        if new_fp not in self.graph.nodes:
            label = f"{activity.split('/')[-1]} (depth {self.graph.get_depth(state_fp)+1})"
            self.graph.add_state(new_fp, label, activity,
                                  depth=self.graph.get_depth(state_fp) + 1,
                                  parent_fp=state_fp)
            self.db.insert_state(new_fp, label, activity, orientation,
                                  depth=self.graph.get_depth(state_fp) + 1)

        self.graph.add_transition(state_fp, new_fp, element, action_type)

        # Navigate back to parent to continue its remaining actions
        navigation.back_navigate(self.device, state_fp, self.graph, self.db, self.cfg)

        return new_fp

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_element_id(self, element: dict) -> str:
        """
        Stable within-state identifier for an element.
        Format: '{resource_id}::{content_desc}::{class_name}'
        If resource_id is empty string, substitute bounds:
          '{left}_{top}::{content_desc}::{class_name}'
        This ensures uniqueness even for elements with no resource_id.
        """
        rid = element.get('resource_id', '').strip()
        if not rid:
            b = element['bounds']
            rid = f"{b['left']}_{b['top']}"
        return f"{rid}::{element.get('content_desc','')}" \
               f"::{element.get('class_name','')}"

    def _element_is_visible(self, element: dict) -> bool:
        """
        Returns True if element has non-zero bounds AND is within screen viewport.
        """
        b = element['bounds']
        if b['right'] <= b['left'] or b['bottom'] <= b['top']:
            return False
        # Must intersect screen rect
        w, h = self.device.window_size()
        if b['right'] < 0 or b['left'] > w or b['bottom'] < 0 or b['top'] > h:
            return False
        return True

    def _execute_gesture(self, element: dict, action_type: str) -> None:
        """Dispatch the correct gesture based on action_type."""
        b = element['bounds']
        cx = (b['left'] + b['right']) // 2
        cy = (b['top'] + b['bottom']) // 2
        w, h = self.device.window_size()
        dispatch = {
            'tap':          lambda: gestures.tap(self.device, cx, cy),
            'long_press':   lambda: gestures.long_press(self.device, cx, cy),
            'swipe_left':   lambda: gestures.swipe_safe(self.device, b['right']-10, cy, b['left']+10, cy, h, w),
            'swipe_right':  lambda: gestures.swipe_safe(self.device, b['left']+10, cy, b['right']-10, cy, h, w),
            'swipe_up':     lambda: gestures.swipe_safe(self.device, cx, b['bottom']-10, cx, b['top']+10, h, w),
            'swipe_down':   lambda: gestures.swipe_safe(self.device, cx, b['top']+10, cx, b['bottom']-10, h, w),
            'pinch_in':     lambda: gestures.pinch_in(self.device, cx, cy, min(b['right']-b['left'], b['bottom']-b['top'])//3),
            'pinch_out':    lambda: gestures.pinch_out(self.device, cx, cy, min(b['right']-b['left'], b['bottom']-b['top'])//3),
            'toggle':       lambda: gestures.tap(self.device, cx, cy),
            'type_text':    lambda: gestures.type_text(self.device, b, element.get('_input_value', 'test input')),
        }
        action = dispatch.get(action_type)
        if action:
            action()
        else:
            log.warning(f"Unknown action_type: {action_type} — defaulting to tap")
            gestures.tap(self.device, cx, cy)

    def _fulfill_precondition(self, element: dict, cls: dict, state_fp: str) -> bool:
        """
        Attempt to fulfill the precondition that enables a CONDITIONAL element.
        Returns True if successful (or if element is now enabled).
        """
        steps = cls.get('precondition_steps', [])
        if not steps:
            return False
        for step in steps:
            step_element = self.db.get_element_by_id(state_fp, step['element_id'])
            if step_element:
                self._execute_gesture(step_element, step['action'])
                temporal.wait_for_ui_stable_wrapper(self.device, self.cfg)
        # Verify element is now enabled
        tree = self.device.get_element_tree()
        for e in tree:
            if self._get_element_id(e) == self._get_element_id(element):
                return e.get('enabled', False)
        return False
```

### `engine/graph.py`

```python
import networkx as nx
import json

class StateGraph:

    def __init__(self):
        self.G = nx.DiGraph()

    def add_state(self, fp: str, label: str, activity: str,
                   depth: int, parent_fp: str = None) -> None:
        self.G.add_node(fp, label=label, activity=activity,
                         depth=depth, parent=parent_fp, explored=False)

    def add_transition(self, from_fp: str, to_fp: str,
                        element: dict, action_type: str,
                        is_cycle: bool = False,
                        is_back_edge: bool = False) -> None:
        self.G.add_edge(from_fp, to_fp,
                         element_id=element.get('resource_id',''),
                         action_type=action_type,
                         is_cycle=is_cycle,
                         is_back_edge=is_back_edge)

    def get_depth(self, fp: str) -> int:
        return self.G.nodes.get(fp, {}).get('depth', 0)

    def get_path_to_root(self, fp: str) -> list[dict]:
        """
        Trace the parent chain from fp back to any root node (depth==0).
        Returns list of dicts: [{from_fp, to_fp, element_id, action_type}, ...]
        ordered from root → fp. Used by navigate_to_state() for path replay.
        """
        path = []
        current = fp
        visited_in_path = set()
        while True:
            parent = self.G.nodes.get(current, {}).get('parent')
            if parent is None or parent in visited_in_path:
                break
            edge_data = self.G.edges.get((parent, current), {})
            path.append({
                'from_fp': parent,
                'to_fp': current,
                'element_id': edge_data.get('element_id', ''),
                'action_type': edge_data.get('action_type', 'tap'),
            })
            visited_in_path.add(current)
            current = parent
        return list(reversed(path))

    def has_path(self, from_fp: str, to_fp: str) -> bool:
        """True if there is any directed path from from_fp to to_fp."""
        try:
            return nx.has_path(self.G, from_fp, to_fp)
        except nx.NetworkXError:
            return False

    def get_unreachable_states(self) -> list[str]:
        """Nodes with no path from any root node (depth==0)."""
        roots = [n for n, d in self.G.nodes(data=True) if d.get('depth', 0) == 0]
        reachable = set()
        for root in roots:
            reachable.update(nx.descendants(self.G, root))
            reachable.add(root)
        return [n for n in self.G.nodes if n not in reachable]

    def save(self, path: str) -> None:
        data = nx.node_link_data(self.G)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, path: str) -> None:
        with open(path) as f:
            data = json.load(f)
        self.G = nx.node_link_graph(data)
```

---
## 5. Layer 3 — LLM Oracle

### `oracle/llm.py`

```python
import requests, json, time, logging

log = logging.getLogger(__name__)

OLLAMA_BASE_URL = "http://localhost:11434"
MODEL           = "llama3.2:3b"
MAX_RETRIES     = 3

def query(system_prompt: str, user_prompt: str,
           images_b64: list[str] = None,
           expect_json: bool = True) -> dict | str:
    """
    POST to Ollama /api/chat.
    images_b64: list of base64-encoded PNG strings (for vision queries).
    expect_json=True → strip markdown fences, parse JSON, return dict.
    expect_json=False → return raw string.
    Raises OracleTimeoutError after MAX_RETRIES failed attempts.
    """
    messages = [{"role": "system", "content": system_prompt}]
    user_content = [{"type": "text", "text": user_prompt}]
    if images_b64:
        for img in images_b64:
            user_content.append({"type": "image_url",
                                   "image_url": {"url": f"data:image/png;base64,{img}"}})
    messages.append({"role": "user", "content": user_content})

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={"model": MODEL, "messages": messages, "stream": False},
                timeout=30
            )
            resp.raise_for_status()
            text = resp.json()['message']['content']
            if expect_json:
                text = text.strip()
                # Strip markdown code fences if present
                if text.startswith("```"):
                    text = text.split("```")[1]
                    if text.startswith("json"):
                        text = text[4:]
                return json.loads(text.strip())
            return text
        except (requests.Timeout, json.JSONDecodeError) as e:
            log.warning(f"Oracle attempt {attempt+1} failed: {e}")
            time.sleep(1)
    raise OracleTimeoutError(f"LLM oracle failed after {MAX_RETRIES} attempts")

class OracleTimeoutError(Exception):
    pass
```

### `oracle/anomaly.py`

```python
# Anomaly detection runs after every single action.
# Priority order: cheap checks first (no LLM), LLM only for ambiguous cases.

ANOMALY_TYPES = [
    'none', 'permission_dialog', 'crash_dialog', 'loading_state',
    'toast_snackbar', 'keyboard_open', 'no_op', 'bixby_intercept',
    'edge_panel', 'split_screen', 'auth_wall', 'confirmation_dialog',
    'app_exit', 'animation_running',
]

SYSTEM_DIALOG_PACKAGES = {
    'com.android.permissioncontroller',
    'android',
    'com.android.systemui',
}

SAMSUNG_BIXBY_PACKAGE   = 'com.samsung.android.bixby.agent'
SAMSUNG_EDGE_PACKAGE    = 'com.samsung.android.app.cocktailbarservice'

def detect_anomaly(before_shot, after_shot,
                    before_tree, after_tree,
                    device, cfg) -> str:
    """
    Run checks in priority order. Return first anomaly found.
    Most checks use element tree — no LLM needed.
    """
    # 1. App exited
    if not device.is_app_foreground(cfg.TARGET_PACKAGE):
        return 'app_exit'

    # 2. Crash dialog (android package + error dialog pattern)
    for e in after_tree:
        if e.get('package') == 'android' and 'Unfortunately' in e.get('text', ''):
            return 'crash_dialog'

    # 3. Permission dialog
    for e in after_tree:
        if e.get('package') == 'com.android.permissioncontroller' and e.get('clickable'):
            return 'permission_dialog'

    # 4. Split screen
    if device.get_window_mode() == 'split':
        return 'split_screen'

    # 5. Soft keyboard
    for e in after_tree:
        if 'InputMethod' in e.get('class_name', '') or \
           e.get('package') == 'com.android.inputmethod.latin':
            return 'keyboard_open'

    # 6. Loading state — ProgressBar or skeleton views
    for e in after_tree:
        cls = e.get('class_name', '')
        if 'ProgressBar' in cls or 'Skeleton' in cls or 'Loading' in cls:
            return 'loading_state'

    # 7. Toast / Snackbar — transient overlay
    for e in after_tree:
        if 'Toast' in e.get('class_name', '') or \
           'Snackbar' in e.get('resource_id', ''):
            return 'toast_snackbar'

    # 8. Samsung Bixby intercept
    for e in after_tree:
        if e.get('package') == SAMSUNG_BIXBY_PACKAGE:
            return 'bixby_intercept'

    # 9. Samsung Edge panel
    for e in after_tree:
        if e.get('package') == SAMSUNG_EDGE_PACKAGE:
            return 'edge_panel'

    # 10. Auth wall — Samsung Account login screen
    for e in after_tree:
        if 'samsung.com' in e.get('text', '').lower() and \
           'sign' in e.get('text', '').lower():
            return 'auth_wall'

    # 11. Confirmation dialog — LLM only (generic text patterns)
    #     Only query LLM if a dialog-like element is present (expensive call)
    dialog_present = any('Dialog' in e.get('class_name', '') or
                          'AlertDialog' in e.get('class_name', '')
                          for e in after_tree)
    if dialog_present:
        result = _llm_detect_confirmation(after_shot)
        if result:
            return 'confirmation_dialog'

    return 'none'

def handle_anomaly(anomaly: str, device, db, cfg) -> bool:
    """
    Attempt recovery. Returns True if recovered, False if unrecoverable.
    See Section 11 for full recovery logic.
    """
    recovery_map = {
        'permission_dialog':    _handle_permission_dialog,
        'crash_dialog':         _handle_crash_dialog,
        'loading_state':        _handle_loading,
        'toast_snackbar':       _handle_toast,
        'keyboard_open':        _handle_keyboard,
        'bixby_intercept':      _handle_bixby,
        'edge_panel':           _handle_edge_panel,
        'split_screen':         _handle_split_screen,
        'auth_wall':            _handle_auth_wall,
        'confirmation_dialog':  _handle_confirmation_dialog,
        'app_exit':             _handle_app_exit,
    }
    handler = recovery_map.get(anomaly)
    if handler:
        return handler(device, db, cfg)
    return False

# ── Individual recovery functions ────────────────────────────────────────────
# Implement each function below. Brief description of what each must do:

def _handle_permission_dialog(device, db, cfg) -> bool:
    """
    Find all clickable buttons in element tree from com.android.permissioncontroller.
    Click the "Allow" / "While using app" button (prefer granular over blanket allow).
    Return True after dismissal.
    """

def _handle_crash_dialog(device, db, cfg) -> bool:
    """
    Log crash to DB anomalies table.
    Find and click OK/Close button in crash dialog.
    Re-launch app: force_stop → launch_app.
    Return False (action that caused crash must not be retried).
    """

def _handle_loading(device, db, cfg) -> bool:
    """
    Call temporal.wait_for_loading(device, cfg.LOADING_WAIT_MAX).
    If loading completes in time → return True.
    If timeout → return False.
    """

def _handle_toast(device, db, cfg) -> bool:
    """Sleep TOAST_WAIT_MS. Toast dismisses itself. Return True."""

def _handle_keyboard(device, db, cfg) -> bool:
    """press_back(device). wait_for_ui_stable(device). Return True."""

def _handle_bixby(device, db, cfg) -> bool:
    """Find and click close button (resource contains 'bixby' + 'close'). Return True."""

def _handle_edge_panel(device, db, cfg) -> bool:
    """Swipe right-to-left across screen to close edge panel. Return True."""

def _handle_split_screen(device, db, cfg) -> bool:
    """Press recent apps key → find and drag divider to full screen. Return True."""

def _handle_auth_wall(device, db, cfg) -> bool:
    """Attempt samsung.handle_samsung_account_gate(device, cfg). Return result."""

def _handle_confirmation_dialog(device, db, cfg) -> bool:
    """Click Cancel (safe default). Log dialog text to DB. Return True."""

def _handle_app_exit(device, db, cfg) -> bool:
    """navigation.handle_exit_app(device, cfg.TARGET_PACKAGE)."""

def _llm_detect_confirmation(screenshot) -> bool:
    """
    Encode screenshot to base64.
    Query LLM with PROMPT_DETECT_ANOMALY (Section 20).
    Return True if LLM identifies a confirmation dialog.
    """
```

---

## 6. State Fingerprinting

### `engine/fingerprint.py`

The fingerprint is the sole identity of a screen state. It must be:
- **Stable:** same screen → same fingerprint on every run
- **Discriminating:** genuinely different screens → different fingerprints
- **Fast:** computed in under 50ms (no LLM)

```python
import hashlib

# Resource IDs known to contain dynamic values — exclude from fingerprint.
# Extend this list as new dynamic IDs are discovered during testing.
DYNAMIC_RESOURCE_ID_BLACKLIST = {
    # System clock / status bar
    "com.android.systemui:id/clock",
    "com.android.systemui:id/battery_level",
    "com.android.systemui:id/battery_text",
    "android:id/statusBarBackground",
    # Samsung Camera
    "com.samsung.android.app.camera:id/timer_text",
    "com.samsung.android.app.camera:id/shot_count",
    # Samsung Health (live sensor readings)
    "com.samsung.android.app.health:id/heartrate_value",
    "com.samsung.android.app.health:id/step_count",
    # Notification badges
    "com.samsung.android.app.launcher:id/badge",
    # Add more as discovered during test runs
}

# INCLUDE: activity, sorted resource_ids, sorted class_names, orientation, nav_label
# EXCLUDE: element text values, checked states, scroll position, timestamps,
#          any resource_id in DYNAMIC_RESOURCE_ID_BLACKLIST

def compute_fingerprint(activity: str,
                         element_tree: list[dict],
                         orientation: str,
                         nav_label: str = "") -> str:
    """
    Returns 16-char hex string (first 16 chars of SHA-256).

    Algorithm:
      resource_ids = sorted({
          e['resource_id'] for e in element_tree
          if e['resource_id']
          and e['resource_id'] not in DYNAMIC_RESOURCE_ID_BLACKLIST
      })
      class_names = sorted({e['class_name'] for e in element_tree})
      raw = f"{activity}||{resource_ids}||{class_names}||{orientation}||{nav_label}"
      return sha256(raw.encode('utf-8')).hexdigest()[:16]
    """
    resource_ids = sorted({
        e['resource_id'] for e in element_tree
        if e.get('resource_id')
        and e['resource_id'] not in DYNAMIC_RESOURCE_ID_BLACKLIST
    })
    class_names = sorted({e['class_name'] for e in element_tree
                           if e.get('class_name')})
    raw = f"{activity}||{resource_ids}||{class_names}||{orientation}||{nav_label}"
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]

def compute_structural_fingerprint(element_tree: list[dict]) -> str:
    """
    Structure-only variant — no activity, no orientation.
    Used for Calculator-class apps where all display states (showing '5', '55',
    '123') must map to one canonical fingerprint.
    Fingerprints on resource_ids + class_names only.
    """
    resource_ids = sorted({
        e['resource_id'] for e in element_tree
        if e.get('resource_id')
        and e['resource_id'] not in DYNAMIC_RESOURCE_ID_BLACKLIST
    })
    class_names = sorted({e['class_name'] for e in element_tree
                           if e.get('class_name')})
    raw = f"structural||{resource_ids}||{class_names}"
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]

def fingerprints_are_semantically_same(fp_a: str, fp_b: str,
                                         elements_a: list[dict],
                                         elements_b: list[dict],
                                         activity_a: str,
                                         activity_b: str,
                                         llm_client) -> bool:
    """
    Called when two fingerprints differ but the LLM should confirm
    they're the same screen with different data (e.g. gallery grid in
    different albums).
    Uses PROMPT_SEMANTIC_DEDUPLICATION (Section 20).
    Cache results by (fp_a, fp_b) pair to avoid repeat LLM calls.
    """
```

---

## 7. Element Harvest Pass

### `engine/harvest.py`

Runs once when entering any new state, **before** building the action queue.
Collects all interactive elements including those hidden below the scroll fold.

```python
class HarvestPass:
    """
    Protocol:
    1. Set engine.harvesting_mode = True
       (suppresses new state registration during scrolling)
    2. Collect elements at current scroll position
    3. For each scrollable container found:
         a. Scroll down one viewport
         b. Wait for UI to stabilize
         c. Collect NEW elements (dedup by element_id key)
         d. Repeat until bottom reached OR two consecutive scrolls yield zero new elements
         e. Scroll container back to top
    4. Set engine.harvesting_mode = False
    5. Return deduplicated master element set

    Termination guarantees:
    - MAX_SCROLL_PAGES cap per container (default: 20) — stops infinite feeds
    - Stop if two consecutive scrolls add zero new elements (lazy-load handled:
      we require TWO zero-yield scrolls, not one, to handle deferred rendering)
    - Stop if container's scroll position does not change after scroll attempt

    Post-harvest validation (filter out before returning):
    - Elements with zero-area bounds
    - Elements not intersecting visible viewport rect
    - Elements from EXCLUDED_PACKAGES
    - Duplicate element_ids (keep first occurrence)
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def run(self, device, screen_w: int, screen_h: int) -> list[dict]:
        seen_ids: set[str] = set()
        master: list[dict] = []

        def collect_new(tree: list[dict]) -> list[dict]:
            new = []
            for e in tree:
                eid = self._element_id(e)
                if eid not in seen_ids and self._is_valid(e, screen_w, screen_h):
                    seen_ids.add(eid)
                    new.append(e)
            return new

        # Initial collection
        initial_tree = device.get_element_tree()
        master.extend(collect_new(initial_tree))

        # Find scrollable containers
        scrollable = [e for e in initial_tree if e.get('scrollable')]
        for container in scrollable:
            new_from_scroll = self._scroll_container(
                device, container, screen_w, screen_h, collect_new)
            master.extend(new_from_scroll)

        return master

    def _scroll_container(self, device, container: dict,
                            screen_w: int, screen_h: int,
                            collect_new) -> list[dict]:
        """Scroll one container and return all newly discovered elements."""
        from controller import gestures
        from controller.device import wait_for_ui_stable

        all_new: list[dict] = []
        zero_yield_count = 0
        last_scroll_pos = None

        for _ in range(self.cfg.MAX_SCROLL_PAGES):
            gestures.scroll_down_in_container(device, container['bounds'])
            wait_for_ui_stable(device, timeout=self.cfg.UI_STABLE_TIMEOUT)

            # Check if scroll position actually changed
            current_scroll = self._get_scroll_position(device, container)
            if current_scroll == last_scroll_pos:
                break  # Hit bottom
            last_scroll_pos = current_scroll

            new = collect_new(device.get_element_tree())
            if len(new) == 0:
                zero_yield_count += 1
                if zero_yield_count >= 2:
                    break  # Two consecutive empty scrolls — truly at bottom
            else:
                zero_yield_count = 0
                all_new.extend(new)

        # Scroll back to top
        gestures.scroll_to_top_of_container(device, container['bounds'])
        wait_for_ui_stable(device, timeout=self.cfg.UI_STABLE_TIMEOUT)

        return all_new

    def _element_id(self, e: dict) -> str:
        """Deduplication key for this harvest pass."""
        rid = e.get('resource_id', '').strip() or \
              f"{e['bounds']['left']}_{e['bounds']['top']}"
        return f"{rid}::{e.get('content_desc','')}::{e.get('class_name','')}"

    def _is_valid(self, e: dict, screen_w: int, screen_h: int) -> bool:
        b = e.get('bounds', {})
        if not b:
            return False
        if b.get('right', 0) <= b.get('left', 0):
            return False
        if b.get('bottom', 0) <= b.get('top', 0):
            return False
        if b.get('right', 0) < 0 or b.get('left', 0) > screen_w:
            return False
        if b.get('bottom', 0) < 0 or b.get('top', 0) > screen_h:
            return False
        if e.get('package') in (self.cfg.EXCLUDED_PACKAGES or set()):
            return False
        return True

    def _get_scroll_position(self, device, container: dict) -> int | None:
        """
        Extract scroll position from container element's scrollY attribute via ADB.
        Returns None if unavailable.
        """
        # adb shell uiautomator dump → parse scrollY from container node
        # Fallback: use screenshot pixel hash of visible area as proxy for position
```

---

## 8. Element Classification System

### `oracle/classifier.py`

```python
from enum import Enum
from oracle.llm import query
from oracle.prompts import PROMPT_CLASSIFY_ELEMENTS
import base64, io, json, logging

log = logging.getLogger(__name__)

class ElementType(str, Enum):
    NAVIGATIONAL = "navigational"  # Opens a new screen
    STATEFUL     = "stateful"      # Mutates local UI state without navigating
    DESTRUCTIVE  = "destructive"   # Data-altering action (delete photo, clear cache)
    GESTURE_ONLY = "gesture_only"  # Requires swipe / pinch / drag (no clickable=true)
    CONDITIONAL  = "conditional"   # Enabled only when a precondition is met
    DEAD         = "dead"          # Present but never becomes interactive
    AUTH_GATE    = "auth_gate"     # Leads to login / biometric / Samsung Account

class ActionType(str, Enum):
    TAP           = "tap"
    LONG_PRESS    = "long_press"
    SWIPE_LEFT    = "swipe_left"
    SWIPE_RIGHT   = "swipe_right"
    SWIPE_UP      = "swipe_up"
    SWIPE_DOWN    = "swipe_down"
    PINCH_IN      = "pinch_in"
    PINCH_OUT     = "pinch_out"
    DRAG          = "drag"
    TYPE_TEXT     = "type_text"
    TOGGLE        = "toggle"         # checkable elements
    SELECT_OPTION = "select_option"  # Spinner / dropdown

# ── Rule-based pre-classification (fast, no LLM) ─────────────────────────────
# Run this first. Only pass elements with low confidence to the LLM.

STATEFUL_CLASS_NAMES = {
    'android.widget.EditText',
    'android.widget.SeekBar',
    'android.widget.NumberPicker',
    'android.widget.Switch',
    'android.widget.ToggleButton',
    'android.widget.CheckBox',
    'android.widget.RadioButton',
    'androidx.appcompat.widget.SwitchCompat',
}

GESTURE_CLASS_NAMES = {
    'android.webkit.WebView',            # Web content — swipeable
    'com.google.android.maps.MapView',   # Maps — pinch/swipe
    'android.widget.VideoView',          # Video — swipe to seek
}

DESTRUCTIVE_TEXT_SIGNALS = {
    'delete', 'remove', 'uninstall', 'clear', 'erase',
    'format', 'reset', 'wipe', 'discard',
}

AUTH_GATE_SIGNALS = {
    'sign in', 'log in', 'samsung account', 'google account',
    'enter password', 'verify identity', 'fingerprint', 'face recognition',
}

def _rule_based_classify(element: dict) -> dict | None:
    """
    Returns classification dict if rule matches with high confidence.
    Returns None if ambiguous (send to LLM).
    """
    cls = element.get('class_name', '')
    text = (element.get('text', '') + ' ' +
            element.get('content_desc', '')).lower()
    enabled = element.get('enabled', True)
    checkable = element.get('checkable', False)
    clickable = element.get('clickable', False)
    scrollable = element.get('scrollable', False)

    # Dead — disabled with no recoverable precondition signal
    if not enabled and not clickable:
        return {'element_type': ElementType.DEAD,
                'action_type': None,
                'confidence': 0.95}

    # Stateful by class
    if cls in STATEFUL_CLASS_NAMES:
        action = ActionType.TOGGLE if checkable else \
                 ActionType.TYPE_TEXT if cls == 'android.widget.EditText' else \
                 ActionType.SWIPE_UP
        return {'element_type': ElementType.STATEFUL,
                'action_type': action,
                'confidence': 0.92}

    # Gesture-only by class (not clickable, but known gesture container)
    if cls in GESTURE_CLASS_NAMES or (scrollable and not clickable):
        return {'element_type': ElementType.GESTURE_ONLY,
                'action_type': ActionType.SWIPE_LEFT,
                'confidence': 0.90}

    # Auth gate by text
    if any(sig in text for sig in AUTH_GATE_SIGNALS):
        return {'element_type': ElementType.AUTH_GATE,
                'action_type': ActionType.TAP,
                'confidence': 0.90}

    # Destructive by text
    if any(sig in text for sig in DESTRUCTIVE_TEXT_SIGNALS):
        return {'element_type': ElementType.DESTRUCTIVE,
                'action_type': ActionType.TAP,
                'confidence': 0.85}

    return None  # Ambiguous — use LLM

# ── LLM batch classification ──────────────────────────────────────────────────

def classify_elements(elements: list[dict],
                       screenshot,
                       cfg) -> list[dict]:
    """
    Classify all elements. Rule-based first, LLM for ambiguous cases.
    LLM calls are batched (cfg.LLM_BATCH_SIZE elements per call).
    Returns list of classification dicts in same order as input elements.
    """
    results = []
    llm_batch = []   # (index, element) pairs needing LLM

    for i, element in enumerate(elements):
        rule_result = _rule_based_classify(element)
        if rule_result:
            results.append((i, rule_result))
        else:
            llm_batch.append((i, element))

    # Batch LLM calls
    screenshot_b64 = _encode_screenshot(screenshot)
    for chunk_start in range(0, len(llm_batch), cfg.LLM_BATCH_SIZE):
        chunk = llm_batch[chunk_start:chunk_start + cfg.LLM_BATCH_SIZE]
        chunk_elements = [e for _, e in chunk]
        chunk_indices = [i for i, _ in chunk]

        try:
            llm_results = _llm_classify_batch(chunk_elements, screenshot_b64)
            for idx, res in zip(chunk_indices, llm_results):
                results.append((idx, res))
        except Exception as e:
            log.error(f"LLM classification failed: {e}")
            # Fallback: classify all as navigational + tap (safe default)
            for idx, _ in chunk:
                results.append((idx, {
                    'element_type': ElementType.NAVIGATIONAL,
                    'action_type': ActionType.TAP,
                    'confidence': 0.0,
                    'reset_mechanism': None,
                    'precondition_steps': [],
                    'input_value': None,
                }))

    # Sort by original index and return in order
    results.sort(key=lambda x: x[0])
    return [r for _, r in results]

def _llm_classify_batch(elements: list[dict], screenshot_b64: str) -> list[dict]:
    """
    Call LLM with PROMPT_CLASSIFY_ELEMENTS.
    Parse the returned JSON array. Validate each entry has required keys.
    """
    elements_json = json.dumps([{
        'element_id': f"{e.get('resource_id','')}::{e.get('content_desc','')}::{e.get('class_name','')}",
        'resource_id': e.get('resource_id', ''),
        'text': e.get('text', ''),
        'content_desc': e.get('content_desc', ''),
        'class_name': e.get('class_name', ''),
        'clickable': e.get('clickable', False),
        'checkable': e.get('checkable', False),
        'enabled': e.get('enabled', True),
        'scrollable': e.get('scrollable', False),
    } for e in elements], indent=2)

    result = query(
        system_prompt=PROMPT_CLASSIFY_ELEMENTS['system'],
        user_prompt=PROMPT_CLASSIFY_ELEMENTS['user'].format(
            elements_json=elements_json),
        images_b64=[screenshot_b64],
        expect_json=True
    )

    if isinstance(result, list):
        return result
    return [result]  # Single element batch

def _encode_screenshot(screenshot) -> str:
    """Convert PIL Image to base64 PNG string."""
    buffer = io.BytesIO()
    screenshot.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('utf-8')
```

---
## 9. Action Execution Protocols

### `handlers/stateful.py`

Handles all STATEFUL elements. The core invariant: leave the screen in the
**same state as before** the test. Every stateful action is wrapped in
reset → act → reset.

```python
def execute_stateful_sequence(device, element: dict,
                               classification: dict,
                               db, cfg) -> None:
    """
    Full protocol:
    1. Identify reset mechanism from classification['reset_mechanism']
       - If resource_id provided → find that element and click it
       - If None → query LLM with PROMPT_FIND_RESET_MECHANISM
       - If LLM returns None → press_back as last resort reset
    2. Execute initial reset (bring to known baseline)
    3. Execute the action
    4. Capture result (screenshot diff + element attribute check)
    5. Log result to DB
    6. Execute final reset (restore baseline)
    """

def _handle_edittext(device, element: dict, reset_fn, db, cfg) -> None:
    """
    Protocol for EditText fields:
    reset_fn()                    ← clear any pre-existing state
    type_text(device, bounds,     ← type LLM-generated valid input for this field
              classification['input_value'])
    screenshot before/after diff  ← validate text appeared in field
    clear_text()                  ← restore empty state
    """

def _handle_toggle(device, element: dict, db, cfg) -> None:
    """
    Protocol for Switch / CheckBox / ToggleButton:
    Record original 'checked' state.
    Click → verify 'checked' flipped.
    Click again → verify restored to original.
    Both states (on→off, off→on) are marked DONE in one sequence.
    """

def _handle_seekbar(device, element: dict, db, cfg) -> None:
    """
    Protocol for SeekBar / Slider:
    Drag to leftmost position (bounds.left + 5, center_y)
    → verify 'progress' attribute changed or screenshot differs.
    Drag to rightmost position (bounds.right - 5, center_y)
    → verify change.
    Drag back to center (restore).
    """

def _handle_number_picker(device, element: dict, db, cfg) -> None:
    """
    Protocol for NumberPicker (e.g. time selector, date picker):
    swipe_up within bounds → verify displayed value changed.
    swipe_down within bounds → verify change.
    Restore to original value by swiping back.
    """

def _handle_calculator_class(device, elements: list[dict],
                               reset_id: str, db, cfg) -> None:
    """
    Called when the entire screen is detected as Calculator-class
    (has digit buttons 0-9 and operator buttons).
    Test each element type in controlled sequence:

    For each digit button (0-9):
      reset() → tap(digit) → assert display shows digit → reset()

    For each operator (+, -, ×, ÷):
      reset() → tap(5) → tap(operator) → tap(3) → tap(=)
      → assert display shows expected result → reset()

    For special functions (%, +/-, √, etc.):
      reset() → tap(known_value) → tap(function)
      → assert display changed → reset()
    """

def _identify_reset_mechanism(device, element: dict,
                               element_tree: list[dict],
                               screenshot) -> str | None:
    """
    1. Search element_tree for elements where text/content_desc contains:
       'AC', 'CE', 'C', 'Clear', 'Reset', 'Cancel', 'Delete', '✕', '×', 'CLR'
       AND element is near or same row as the stateful element.
    2. If found → return resource_id of that element.
    3. If not found → query LLM with PROMPT_FIND_RESET_MECHANISM.
    4. If LLM returns None → return None (caller uses press_back as fallback).
    """
```

### `handlers/navigation.py`

```python
def back_navigate(device, expected_fp: str, graph, db, cfg) -> bool:
    """
    Return to parent state after exploring a child.
    Strategy (try each in order):
    1. press_back() → wait_for_ui_stable() → compute fingerprint
       If fingerprint == expected_fp → return True
    2. Try press_back() up to BACK_NAV_RETRIES times total
    3. If still wrong screen → navigate_to_state(device, expected_fp, graph, db, cfg)
    4. If that fails → force_stop → launch_app → navigate_to_state
    5. If still fails → log navigation_failure, mark state unreachable, return False
    """

def navigate_to_state(device, target_fp: str, graph, db, cfg) -> bool:
    """
    Replay the stored path from root to target_fp.
    path = graph.get_path_to_root(target_fp)
    For each step in path:
      1. Find element by element_id in current element tree
      2. Execute stored action_type on it
      3. wait_for_ui_stable()
      4. Verify fingerprint after each step matches expected intermediate fp
      5. If mismatch → abort replay, return False
    Return True if final fingerprint == target_fp.
    """

def handle_exit_app(device, package: str) -> bool:
    """
    Target app exited (intent to another app, or user pressed home).
    1. press_back() up to 5 times, checking is_app_foreground after each
    2. If recovered → return True
    3. If not → launch_app(device, package) → wait_for_loading → return True
    """

def launch_all_deeplinks(device, package: str, db, cfg) -> list[str]:
    """
    Read all Activities declared in app manifest:
    adb shell pm dump {package} | grep 'Activity{'
    For each Activity with an exported intent-filter:
      launch_deeplink(device, package, activity_uri)
      wait_for_ui_stable()
      compute fingerprint → if new → add to graph as root node
    Returns list of new fingerprints discovered via deeplinks.
    Used during session init (Section 17) to find deeplink-only screens.
    """
```

### `handlers/temporal.py`

```python
import time

PROGRESS_BAR_CLASSES = {
    'android.widget.ProgressBar',
    'androidx.core.widget.ContentLoadingProgressBar',
    'com.airbnb.lottie.LottieAnimationView',
}
SKELETON_RESOURCE_SIGNALS = {'skeleton', 'loading', 'shimmer', 'placeholder'}

def setup_session_environment(device) -> None:
    """
    Called once at session start. Prepares device for deterministic testing.
    1. set_dnd(device, True)          — block all notification interrupts
    2. disable_animations(device)     — animations → scale 0 (faster, more stable)
    3. set_orientation_lock(device, True, 'portrait')  — freeze orientation
    4. grant_all_permissions(device, TARGET_PACKAGE)   — pre-grant permissions
    5. block_samsung_internet_ads(device)               — disable ad packages
    Log each step completion.
    """

def teardown_session_environment(device) -> None:
    """
    Called at session end (success or crash).
    1. restore_animations(device)
    2. set_dnd(device, False)
    3. set_orientation_lock(device, False)
    """

def wait_for_loading(device, max_seconds: float = 30) -> bool:
    """
    Poll every 0.5s. Look for ProgressBar class names or skeleton resource IDs.
    Return True when no loading indicators remain.
    Return False if max_seconds exceeded.
    """
    deadline = time.time() + max_seconds
    while time.time() < deadline:
        tree = device.get_element_tree()
        loading = any(
            e.get('class_name', '') in PROGRESS_BAR_CLASSES or
            any(s in e.get('resource_id', '').lower() for s in SKELETON_RESOURCE_SIGNALS)
            for e in tree
        )
        if not loading:
            return True
        time.sleep(0.5)
    return False

def wait_for_animation(device) -> None:
    """
    Read adb shell getprop sys.display.animation_time.
    If non-zero → sleep ANIMATION_WAIT_MS ms and recheck.
    Then call wait_for_ui_stable() to confirm tree has stabilized.
    Max 3 iteration cap to prevent infinite wait on buggy devices.
    """

def wait_for_ui_stable_wrapper(device, cfg) -> bool:
    """Thin wrapper: device.wait_for_ui_stable(cfg.UI_STABLE_TIMEOUT, cfg.UI_STABLE_INTERVAL)"""
```

---

## 10. Loop Prevention — Five Mechanisms

All five mechanisms are enforced independently in `engine/traversal.py`.
All five must pass for any action to execute. None can be disabled at runtime.

### Mechanism 1 — (State, Element, Action) Triple Deduplication

```python
# In TraversalEngine._process_element():
triple_key = f"{state_fp}::{element_id}::{action_type}"
if self.db.triple_is_done(triple_key):
    return   # NEVER re-execute — permanent across session and resume
```

Stored in SQLite `actions` table. Survives crashes. Resumed sessions load
the full DONE set before starting the BFS loop.

### Mechanism 2 — Maximum Graph Depth

```python
# In TraversalEngine._process_element():
MAX_DEPTH = 15   # config.py

if self.graph.get_depth(state_fp) >= MAX_DEPTH:
    self.db.mark_triple(triple_key, 'depth_exceeded')
    log.warning(f"[DEPTH] Max depth {MAX_DEPTH} reached at {state_fp}")
    return
```

States at depth ≥ 15 are logged for human review. They almost always
indicate a loop or irrelevant deeply-nested screen.

### Mechanism 3 — Global Action Budget

```python
# In TraversalEngine.run():
MAX_TOTAL_ACTIONS = 50_000   # config.py

self.action_budget -= 1
if self.action_budget <= 0:
    log.error("[BUDGET] Budget exhausted — generating partial report")
    return
```

Budget exhaustion signals a structural problem (near-infinite state space).
The coverage report shows exactly where the budget ran out, enabling diagnosis.

### Mechanism 4 — Self-Loop and Back-Edge Detection

```python
# In TraversalEngine.execute_action():

# Self-loop: action returns to same state
if new_fp == state_fp:
    self.graph.add_transition(state_fp, new_fp, element, action_type, is_cycle=True)
    self.db.mark_triple(triple_key, 'no_op')
    return None   # Do NOT re-queue

# Back-edge: action reaches already-visited state
if new_fp in self.visited:
    self.graph.add_transition(state_fp, new_fp, element, action_type, is_back_edge=True)
    self.db.mark_triple(triple_key, 'done')
    return None   # Record edge but do not re-explore
```

### Mechanism 5 — Frontier Flap Detection

```python
# In TraversalEngine.run():
FLAP_THRESHOLD = 3   # config.py — max times a state may be re-added to frontier

if self.db.get_frontier_add_count(state_fp) > FLAP_THRESHOLD:
    self.db.mark_state_status(state_fp, 'flapping')
    log.warning(f"[FLAP] State {state_fp} blacklisted from frontier")
    continue
```

A state that keeps re-appearing in the frontier without being resolved
indicates a cycle in the graph that the other mechanisms didn't catch.

---

## 11. Failure Mode Catalogue & Handlers

Every known failure mode, its detection method, and recovery action.

| Failure Mode | Detection | Recovery | Retries action? |
|---|---|---|---|
| **Scroll reveals new elements** | Harvest pass scrolls and sees new resource_ids | Add to current state's action queue during harvest | N/A (not a failure) |
| **Stateful input accumulation** | Element class in STATEFUL_CLASS_NAMES | reset → act → reset sequence (Section 9) | N/A |
| **Invisible / zero-bound element** | Bounds check in `_element_is_visible()` | Skip + log 'invisible' | No |
| **Conditionally enabled element** | `enabled=false` in element tree | Identify and fulfill precondition | Yes (once) |
| **Gesture-only element** | Not clickable, gesture class or LLM vision | Execute appropriate gesture (swipe/pinch/drag) | N/A |
| **Back nav fails** | Fingerprint mismatch after press_back | Replay full path from root | Yes (once) |
| **Exit app** | `is_app_foreground()` returns False | press_back loop → re-launch | Yes |
| **Deeplink-only screen** | Not reachable via BFS from any root | Launch via intent at session start | N/A |
| **Swipe triggers notification panel** | Swipe starts within SWIPE_TOP_MARGIN | `swipe_safe()` rejects — logs 'safe_zone_rejected' | No |
| **Swipe triggers Edge panel** | Swipe starts within SWIPE_RIGHT_MARGIN of right edge | `swipe_safe()` rejects | No |
| **Permission dialog** | `com.android.permissioncontroller` package in tree | Click Allow button | Yes |
| **Crash dialog** | `android` package + error text in tree | Log + dismiss + re-launch | No |
| **Loading skeleton** | ProgressBar or skeleton class in tree | `wait_for_loading()` up to 30s | Yes (once) |
| **Animation blocking tap** | Post-action fingerprint unstable | `wait_for_animation()` | Yes |
| **Toast / Snackbar** | 'Toast' in class or 'snackbar' in resource_id | Sleep 2.5s (auto-dismisses) | Yes |
| **Soft keyboard covers elements** | InputMethod window in tree | press_back to dismiss | Yes |
| **Dynamic content in fingerprint** | State explosion (many near-identical states) | DYNAMIC_RESOURCE_ID_BLACKLIST exclusion | N/A |
| **Structurally identical screens** | Different nav path, same resource_ids | Nav label in fingerprint distinguishes them | N/A |
| **Orientation change** | Harvest sees different element set | Orientation locked at session start | N/A |
| **Multi-window / split screen** | `get_window_mode()` returns 'split' | Restore to single window | Yes |
| **DeX / freeform mode** | `get_window_mode()` returns 'freeform' | Force windowed → or log and skip | No |
| **Time-dependent UI** | Elements appear only at certain hours | Use structural fingerprint; or set mock time | N/A |
| **Network-dependent UI** | Missing tabs/features when offline | Run two passes: online + offline | N/A |
| **A/B test variant** | Different resource_ids across accounts | Document account/device used with report | N/A |
| **First-run onboarding** | Different UI on first launch | Separate `first_run` test mode | N/A |
| **Flaky element (appears sometimes)** | Element in tree on some runs only | Retry harvest N times; mark 'flaky' if inconsistent | Yes (up to 3) |

---

## 12. Samsung-Specific Anomaly Handlers

### `handlers/samsung.py`

```python
# Samsung One UI introduces anomalies not present in stock Android.
# This module handles all of them.

BIXBY_PACKAGE = 'com.samsung.android.bixby.agent'
EDGE_PACKAGE  = 'com.samsung.android.app.cocktailbarservice'
KNOX_PACKAGE  = 'com.samsung.android.knox.container'

SAMSUNG_AD_PACKAGES = {
    'com.samsung.android.app.spage',          # Samsung Free
    'com.samsung.android.adservice',          # Ad network
}

# ── Bixby ─────────────────────────────────────────────────────────────────────

def detect_bixby(element_tree: list[dict]) -> bool:
    """Any element with package == BIXBY_PACKAGE."""
    return any(e.get('package') == BIXBY_PACKAGE for e in element_tree)

def dismiss_bixby(device) -> None:
    """
    1. Search tree for button with resource_id containing 'close' or 'dismiss'
       AND package == BIXBY_PACKAGE
    2. Tap it.
    3. If not found → press_back()
    4. wait_for_ui_stable()
    """

# ── Edge Panel ────────────────────────────────────────────────────────────────

def detect_edge_panel(element_tree: list[dict]) -> bool:
    """Any element with package == EDGE_PACKAGE."""
    return any(e.get('package') == EDGE_PACKAGE for e in element_tree)

def dismiss_edge_panel(device) -> None:
    """
    Swipe from right-to-left across the screen center.
    swipe_safe(device, screen_width - 10, screen_height//2,
                       screen_width//2,   screen_height//2, ...)
    wait_for_ui_stable()
    """

# ── Samsung One UI Confirmation Dialogs ───────────────────────────────────────

def detect_one_ui_confirmation(element_tree: list[dict]) -> bool:
    """
    One UI confirmation pattern:
    - AlertDialog class present
    - Contains two buttons (OK/Cancel or Yes/No or Delete/Keep)
    - One button text contains a destructive verb
    Returns True if this pattern matches.
    """

def handle_one_ui_confirmation(device) -> None:
    """
    Click the NON-destructive button (Cancel / Keep / No).
    This is the safe default — we never confirm destructive actions.
    Log the dialog title and both button labels to DB anomalies table.
    """

# ── Samsung Account Gate ──────────────────────────────────────────────────────

def handle_samsung_account_gate(device, cfg) -> bool:
    """
    Detected: Samsung Account sign-in screen (activity contains 'SignIn' or
    screen contains 'Samsung account' text with an email input).
    Steps:
    1. Find email EditText → type cfg.SAMSUNG_TEST_EMAIL
    2. Find password EditText → type cfg.SAMSUNG_TEST_PASSWORD
    3. Find and tap 'Sign in' button
    4. wait_for_loading() — account auth may take 2-5s
    5. If 2FA screen appears → log and return False
       (test account must have 2FA disabled)
    6. Verify Samsung Account gate is gone → return True
    """

# ── Knox Work Profile ─────────────────────────────────────────────────────────

def handle_knox_prompt(device) -> None:
    """
    Knox work profile prompts appear when testing Secure Folder or work apps.
    Find and click 'Cancel' or 'Later' in the Knox dialog.
    If Knox authentication is required, mark screen as 'knox_gated' and skip.
    """

# ── DeX Mode ─────────────────────────────────────────────────────────────────

def handle_dex_mode(device, cfg) -> None:
    """
    Samsung DeX (freeform windowing mode) detected via get_window_mode() == 'freeform'.
    Options (configure in cfg.DEX_HANDLING):
    'skip'    → log 'dex_mode_detected', continue without testing DeX layout
    'force'   → adb shell wm size reset → force app to portrait fullscreen
    Default: 'skip'
    """

# ── Ad Blocking ───────────────────────────────────────────────────────────────

def block_samsung_ads(device) -> None:
    """
    Disable Samsung ad packages before testing apps that show ads.
    adb shell pm disable-user --user 0 com.samsung.android.adservice
    adb shell pm disable-user --user 0 com.samsung.android.app.spage
    These are re-enabled by teardown_session_environment().
    """

def restore_samsung_ads(device) -> None:
    """
    adb shell pm enable com.samsung.android.adservice
    adb shell pm enable com.samsung.android.app.spage
    """

# ── Physical button alternatives ──────────────────────────────────────────────

SAMSUNG_KEYCODE_MAP = {
    'shutter':      'KEYCODE_CAMERA',       # Camera shutter
    'volume_up':    'KEYCODE_VOLUME_UP',    # Alternative shutter on some models
    'volume_down':  'KEYCODE_VOLUME_DOWN',  # Alternative shutter
    'bixby_button': 'KEYCODE_ASSIST',       # Bixby button (side key)
    'power':        'KEYCODE_POWER',
    's_pen_button': 'KEYCODE_STYLUS_BUTTON_PRIMARY',
}

def test_physical_buttons(device, db, cfg) -> None:
    """
    For each key in SAMSUNG_KEYCODE_MAP:
    1. Capture screenshot before
    2. send_keyevent(device, keycode)
    3. wait_for_ui_stable()
    4. Capture screenshot after
    5. If screenshots differ → log as 'physical_button_action_discovered'
       and add resulting state to frontier if new fingerprint
    Run this once per session after main BFS completes.
    """
```

---

## 13. Destructive Action Guard

### `handlers/destructive.py`

Two independent layers. Layer 2 (hard blocklist) cannot be disabled by any
config, LLM output, or runtime condition.

```python
# ── Layer 2 — Hard blocklist (enforced in code, never in LLM) ─────────────────

# Matched case-insensitively against (element.text + element.content_desc)
DESTRUCTIVE_TEXT_BLOCKLIST = [
    "factory reset",
    "master reset",
    "erase all",
    "wipe data",
    "wipe partition",
    "delete all",
    "format sd",
    "format storage",
    "format partition",
    "remove account",
    "delete account",
    "uninstall",
    "clear all data",
    "restore defaults",
    "restore factory",
    "initialize device",
    "reset network",
    "reset all settings",
    "reboot to recovery",
    "deep reset",            # Samsung-specific factory reset label
]

# If current activity matches these — skip ALL actions on this screen
DESTRUCTIVE_ACTIVITY_BLOCKLIST = [
    "MasterClearActivity",
    "FactoryResetActivity",
    "DeepResetActivity",
    "WipeActivity",
    "ResetActivity",
]

def is_blocklisted(element: dict, activity: str) -> bool:
    """
    Called before EVERY action. Purely deterministic — no LLM.
    Returns True if element text matches any blocklist pattern,
    OR if current activity matches any blocked activity pattern.
    """
    element_text = (
        element.get('text', '') + ' ' + element.get('content_desc', '')
    ).lower().strip()

    for pattern in DESTRUCTIVE_TEXT_BLOCKLIST:
        if pattern in element_text:
            return True

    for blocked in DESTRUCTIVE_ACTIVITY_BLOCKLIST:
        if blocked in activity:
            return True

    return False

# ── Layer 1 — LLM-classified DESTRUCTIVE elements (non-blocklisted) ───────────
# e.g. "Delete photo", "Clear cache", "Remove from list" — reversible-ish

def execute_with_guard(device, element: dict, action_type: str,
                        classification: dict, db, checkpoint,
                        checkpoint_id: str, cfg) -> bool:
    """
    For DESTRUCTIVE elements NOT on the hard blocklist.
    Protocol:
    1. checkpoint already saved (caller's responsibility before calling this)
    2. Execute the action
    3. wait_for_ui_stable()
    4. Detect if action succeeded (screenshot diff + anomaly check)
    5. Log result to DB
    6. Rollback: checkpoint.rollback(checkpoint_id, device, db)
    Returns True if execution completed (even if action had no visible effect).
    """
```

---

## 14. Checkpoint & Rollback System

### `persistence/checkpoint.py`

Lightweight state snapshot used before destructive actions.
Does **not** require full device backup — only stores enough to re-navigate.

```python
import uuid, json, time

class Checkpoint:

    def save(self,
             state_fp: str,
             path_from_root: list[dict],
             element: dict,
             device,
             db) -> str:
        """
        Saves to SQLite checkpoints table.
        Stores:
        - state_fp: fingerprint of state before action
        - path_json: JSON of action steps from root → this state
        - screenshot_path: saves current screenshot to disk
        - done_triples_json: snapshot of all DONE triple keys at this moment
        Returns checkpoint_id (UUID string).
        """
        chk_id = str(uuid.uuid4())
        screenshot = device.screenshot()
        screenshot_path = f"{db.cfg.SCREENSHOT_DIR}/chk_{chk_id}.png"
        screenshot.save(screenshot_path)
        done_triples = db.get_all_done_triple_keys()
        db.insert_checkpoint(chk_id, state_fp, path_from_root,
                              screenshot_path, done_triples)
        return chk_id

    def rollback(self, checkpoint_id: str, device, db) -> bool:
        """
        Restore agent to the pre-destructive-action state.
        Steps:
        1. Load checkpoint from DB by checkpoint_id
        2. force_stop(TARGET_PACKAGE) → launch_app(TARGET_PACKAGE)
        3. wait_for_loading()
        4. Replay path_from_root step by step
        5. After each step: verify fingerprint matches expected intermediate fp
        6. Final verify: fingerprint matches checkpoint's state_fp
        7. If verify fails → log 'rollback_failure', return False
        Returns True on success.
        Note: Does NOT restore deleted files or database entries in the app.
              Rollback restores agent navigation position only.
        """
```

---
## 15. SQLite Persistence Schema

### `persistence/db.py`

All state is written to SQLite immediately. The agent can crash at any point
and resume from exactly where it stopped.

```sql
-- Run all CREATE TABLE IF NOT EXISTS statements on startup (db.migrate())

CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,       -- UUID
    package     TEXT NOT NULL,
    app_name    TEXT,
    test_mode   TEXT DEFAULT 'normal',  -- 'normal' | 'first_run'
    started_at  DATETIME NOT NULL,
    ended_at    DATETIME,
    status      TEXT DEFAULT 'running'  -- running | completed | crashed | resumed
);

CREATE TABLE IF NOT EXISTS states (
    fingerprint     TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES sessions(id),
    label           TEXT,               -- Human-readable name (LLM-generated or activity class)
    activity        TEXT,               -- Full activity class string
    orientation     TEXT,               -- 'portrait' | 'landscape'
    nav_label       TEXT,               -- Tab/menu label used to reach this state
    depth           INTEGER DEFAULT 0,
    parent_fp       TEXT,               -- Fingerprint of parent state
    element_count   INTEGER DEFAULT 0,
    explored        BOOLEAN DEFAULT 0,
    frontier_add_count INTEGER DEFAULT 0,  -- For flap detection
    status          TEXT DEFAULT 'pending',
    --  pending | explored | depth_exceeded | flapping
    --  auth_gated | unreachable | knox_gated | dex_mode
    created_at      DATETIME NOT NULL
);

CREATE TABLE IF NOT EXISTS actions (
    id              TEXT PRIMARY KEY,   -- UUID
    session_id      TEXT NOT NULL REFERENCES sessions(id),
    state_fp        TEXT NOT NULL REFERENCES states(fingerprint),
    element_id      TEXT NOT NULL,      -- '{resource_id}::{content_desc}::{class_name}'
    element_type    TEXT,               -- ElementType enum value
    action_type     TEXT,               -- ActionType enum value
    status          TEXT DEFAULT 'pending',
    --  pending | done | no_op | crash_trigger | blocklisted
    --  timeout | skipped | excluded_package | invisible | depth_exceeded
    --  flapping | auth_gate | no_op | anomaly_* | app_exit
    result_state_fp TEXT,               -- Fingerprint of resulting state (if navigational)
    anomaly_type    TEXT,
    duration_ms     INTEGER,
    created_at      DATETIME NOT NULL,
    completed_at    DATETIME,
    UNIQUE(state_fp, element_id, action_type)
);

CREATE TABLE IF NOT EXISTS transitions (
    id          TEXT PRIMARY KEY,   -- UUID
    from_fp     TEXT NOT NULL REFERENCES states(fingerprint),
    to_fp       TEXT NOT NULL REFERENCES states(fingerprint),
    element_id  TEXT,
    action_type TEXT,
    is_cycle    BOOLEAN DEFAULT 0,
    is_back_edge BOOLEAN DEFAULT 0,
    created_at  DATETIME NOT NULL
);

CREATE TABLE IF NOT EXISTS anomalies (
    id              TEXT PRIMARY KEY,   -- UUID
    session_id      TEXT NOT NULL REFERENCES sessions(id),
    state_fp        TEXT,
    action_id       TEXT REFERENCES actions(id),
    anomaly_type    TEXT NOT NULL,
    recovered       BOOLEAN,
    details         TEXT,               -- JSON blob: dialog text, crash message, etc.
    created_at      DATETIME NOT NULL
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id              TEXT PRIMARY KEY,   -- UUID
    session_id      TEXT NOT NULL REFERENCES sessions(id),
    state_fp        TEXT,
    path_json       TEXT,               -- JSON: [{from_fp, to_fp, element_id, action_type}]
    screenshot_path TEXT,
    done_triples_json TEXT,             -- JSON array of all DONE triple keys at checkpoint time
    created_at      DATETIME NOT NULL
);

CREATE TABLE IF NOT EXISTS elements (
    id              TEXT PRIMARY KEY,   -- '{state_fp}::{element_id}'
    session_id      TEXT NOT NULL REFERENCES sessions(id),
    state_fp        TEXT NOT NULL REFERENCES states(fingerprint),
    element_id      TEXT NOT NULL,
    resource_id     TEXT,
    content_desc    TEXT,
    class_name      TEXT,
    text_value      TEXT,
    element_type    TEXT,
    action_type     TEXT,
    bounds          TEXT,               -- JSON: {left, top, right, bottom}
    clickable       BOOLEAN,
    checkable       BOOLEAN,
    scrollable      BOOLEAN,
    enabled         BOOLEAN,
    input_value     TEXT,               -- LLM-generated value for type_text elements
    created_at      DATETIME NOT NULL
);

-- Coverage summary view (used by reporter)
CREATE VIEW IF NOT EXISTS coverage_summary AS
SELECT
    COUNT(DISTINCT a.state_fp)                                          AS total_states,
    COUNT(a.id)                                                          AS total_action_pairs,
    SUM(CASE WHEN a.status IN ('done','no_op','crash_trigger',
              'blocklisted','invisible','excluded_package') THEN 1 ELSE 0 END) AS covered_pairs,
    SUM(CASE WHEN a.status = 'done'          THEN 1 ELSE 0 END)        AS done,
    SUM(CASE WHEN a.status = 'no_op'         THEN 1 ELSE 0 END)        AS no_op,
    SUM(CASE WHEN a.status = 'crash_trigger' THEN 1 ELSE 0 END)        AS crashes,
    SUM(CASE WHEN a.status = 'blocklisted'   THEN 1 ELSE 0 END)        AS blocklisted,
    SUM(CASE WHEN a.status = 'pending'       THEN 1 ELSE 0 END)        AS pending,
    SUM(CASE WHEN a.status LIKE 'anomaly_%'  THEN 1 ELSE 0 END)        AS anomalies
FROM actions;

-- Per-action-type breakdown (used by reporter)
CREATE VIEW IF NOT EXISTS coverage_by_action_type AS
SELECT
    action_type,
    COUNT(*) AS total,
    SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done
FROM actions
GROUP BY action_type;
```

### Key DB methods to implement in `persistence/db.py`

```python
# All methods are synchronous. Use a single connection with WAL journal mode.
# sqlite3.connect(db_path, check_same_thread=False)
# conn.execute("PRAGMA journal_mode=WAL")

def triple_is_done(self, triple_key: str) -> bool:
    """Check actions table: status != 'pending' for this (state_fp, element_id, action_type)."""

def mark_triple(self, triple_key: str, status: str) -> None:
    """INSERT OR REPLACE into actions with given status and completed_at=now."""

def mark_state_status(self, fp: str, status: str) -> None:
    """UPDATE states SET status=?, explored=1 WHERE fingerprint=?"""

def get_frontier_add_count(self, fp: str) -> int:
    """SELECT frontier_add_count FROM states WHERE fingerprint=?"""

def increment_frontier_count(self, fp: str) -> None:
    """UPDATE states SET frontier_add_count = frontier_add_count + 1"""

def get_all_done_triple_keys(self) -> set[str]:
    """SELECT element_id, action_type, state_fp FROM actions WHERE status != 'pending'"""
    """Reconstruct triple_key strings into a set."""

def insert_checkpoint(self, chk_id, state_fp, path, screenshot_path, done_triples) -> None:
    """INSERT into checkpoints."""

def load_done_triples_for_resume(self, session_id: str) -> set[str]:
    """Load all DONE triples from a previous crashed session for resume."""

def get_state_activity(self, fp: str) -> str:
    """SELECT activity FROM states WHERE fingerprint=?"""
```

---

## 16. Coverage Reporter

### `reporter/coverage.py` and `reporter/report.py`

```python
def compute_coverage(db) -> dict:
    """
    Returns a dict with all coverage metrics.
    Query the coverage_summary and coverage_by_action_type views.
    Add: unreachable_states, auth_gated_states, flapping_states, crash_triggers.

    Return structure:
    {
      "session_id": str,
      "package": str,
      "total_states": int,
      "explored_states": int,
      "total_action_pairs": int,
      "covered_pairs": int,
      "coverage_pct": float,           # covered_pairs / total_action_pairs * 100
      "by_action_type": {
        "tap":       {"total": int, "done": int, "pct": float},
        "toggle":    {...},
        "type_text": {...},
        ...
      },
      "crash_triggers": [
        {"state_fp": str, "element_id": str, "action_type": str,
         "state_label": str}
      ],
      "unreachable_states": [{"fp": str, "label": str}],
      "auth_gated_states":  [{"fp": str, "label": str}],
      "flapping_states":    [{"fp": str, "label": str}],
      "anomaly_summary": {
        "permission_dialog": int,
        "crash_dialog": int,
        "bixby_intercept": int,
        ...
      },
      "duration_seconds": float
    }
    """

def generate_report(db, graph, output_dir: str) -> None:
    """
    Writes to output_dir:
    - coverage_report.json  — full machine-readable data (compute_coverage())
    - coverage_report.html  — human-readable report

    HTML report sections:
    1. Header — package name, session ID, date/time
    2. Summary card — coverage %, states, actions, crashes, duration
    3. Coverage bar chart — by action type (tap / toggle / swipe / etc.)
    4. State graph — embed NetworkX graph as JSON, render with D3.js force layout
       Color coding: explored=green, pending=yellow, unreachable=red, auth_gated=grey
    5. Crash triggers table — element label, state, action type
    6. Uncovered elements table — all actions still in 'pending' status
    7. Anomaly log — type, count, example state
    8. Unreachable / auth-gated / flapping states list
    """
```

---

## 17. Session Lifecycle

### `main.py`

```python
import click

@click.command()
@click.option('--package',   required=True, help='Target app package name')
@click.option('--serial',    required=True, help='ADB device serial')
@click.option('--mode',      default='normal', type=click.Choice(['normal','first_run']))
@click.option('--resume',    default=None,  help='Session ID to resume')
@click.option('--output',    default='./output')
@click.option('--db',        default='./data/agent.db')
def main(package, serial, mode, resume, output, db):
    cfg = Config(package, serial, mode, output, db)
    if resume:
        resume_session(resume, cfg)
    else:
        run_session(cfg)

def run_session(cfg):

    # ── PHASE 0: Environment setup ────────────────────────────────────────────
    device = controller.connect(cfg.DEVICE_SERIAL)
    db = SQLiteDB(cfg.DB_PATH, cfg)
    db.migrate()
    session_id = db.create_session(cfg.TARGET_PACKAGE, cfg.TEST_MODE)
    graph = StateGraph()

    temporal.setup_session_environment(device)
    # Disables animations, enables DND, locks orientation, grants permissions, blocks ads

    # ── PHASE 1: Pre-test configuration ──────────────────────────────────────
    if cfg.VERIFY_SAMSUNG_ACCOUNT:
        device.launch_app(cfg.TARGET_PACKAGE)
        temporal.wait_for_loading(device)
        tree = device.get_element_tree()
        if samsung.detect_auth_wall(tree):
            samsung.handle_samsung_account_gate(device, cfg)

    if cfg.TEST_MODE == 'first_run':
        device.clear_app_data(cfg.TARGET_PACKAGE)
        # First-run pass uses a separate graph and DB session

    # ── PHASE 2: Seed state injection ────────────────────────────────────────
    seeds = load_seed_states(cfg.SEED_STATES_PATH)
    for seed in seeds:
        device.launch_app(cfg.TARGET_PACKAGE)
        # Navigate to seed state using seed['setup_path']
        temporal.wait_for_loading(device)
        tree = device.get_element_tree()
        activity = device.get_current_activity()
        orientation = device.get_orientation()
        fp = fingerprint.compute_fingerprint(activity, tree, orientation, seed['label'])
        graph.add_state(fp, seed['label'], activity, depth=0)
        db.insert_state(fp, seed['label'], activity, orientation, depth=0)
        engine.frontier.append(fp)

    # ── PHASE 3: Deeplink discovery ────────────────────────────────────────────
    deeplink_fps = navigation.launch_all_deeplinks(device, cfg.TARGET_PACKAGE, db, cfg)
    for dfp in deeplink_fps:
        if dfp not in graph.nodes:
            graph.add_state(dfp, 'deeplink_entry', ..., depth=0)
        engine.frontier.append(dfp)

    # ── PHASE 4: Main app entry point ─────────────────────────────────────────
    device.force_stop(cfg.TARGET_PACKAGE)
    device.launch_app(cfg.TARGET_PACKAGE)
    temporal.wait_for_loading(device)
    temporal.wait_for_animation(device)

    tree = device.get_element_tree()
    activity = device.get_current_activity()
    orientation = device.get_orientation()
    root_fp = fingerprint.compute_fingerprint(activity, tree, orientation)
    graph.add_state(root_fp, 'App root', activity, depth=0)
    db.insert_state(root_fp, 'App root', activity, orientation, depth=0)
    engine.frontier.appendleft(root_fp)   # BFS starts from app root

    # ── PHASE 5: BFS traversal ────────────────────────────────────────────────
    engine = TraversalEngine(device, db, graph, cfg)

    try:
        engine.run()
    except KeyboardInterrupt:
        log.info("[SESSION] Interrupted — state saved. Resume with --resume {session_id}")
        db.update_session_status(session_id, 'crashed')
    except Exception as e:
        log.exception(f"[SESSION] Fatal error: {e}")
        db.update_session_status(session_id, 'crashed')
        raise
    else:
        db.update_session_status(session_id, 'completed')

    # ── PHASE 6: Physical button tests ────────────────────────────────────────
    samsung.test_physical_buttons(device, db, cfg)

    # ── PHASE 7: Teardown and report ─────────────────────────────────────────
    temporal.teardown_session_environment(device)
    graph.save(f"{cfg.OUTPUT_DIR}/state_graph.json")
    reporter.generate_report(db, graph, cfg.OUTPUT_DIR)
    log.info(f"[SESSION] Complete. Report: {cfg.OUTPUT_DIR}/coverage_report.html")

def resume_session(session_id: str, cfg):
    """
    Resume a crashed session.
    1. Load graph from state_graph.json
    2. Load visited set from DB (states WHERE status='explored')
    3. Load DONE triples from DB (actions WHERE status != 'pending')
    4. Rebuild frontier from states WHERE status='pending' ORDER BY depth ASC
    5. Initialize TraversalEngine with loaded state
    6. engine.run() — continues from where it stopped
    """

def load_seed_states(path: str) -> list[dict]:
    """Load seeds/seed_states.json. Return empty list if file not found."""
    import json, os
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)
```

---

## 18. Configuration Reference

### `config.py`

```python
# All tunables in one place. Override via environment variables in production.

import os

class Config:
    def __init__(self, package=None, serial=None, mode='normal',
                 output='./output', db='./data/agent.db'):

        # ── Device ────────────────────────────────────────────────────────────
        self.DEVICE_SERIAL    = serial or os.getenv('DEVICE_SERIAL', 'emulator-5554')
        self.TARGET_PACKAGE   = package or os.getenv('TARGET_PACKAGE', '')

        # ── LLM ──────────────────────────────────────────────────────────────
        self.OLLAMA_BASE_URL   = os.getenv('OLLAMA_URL', 'http://localhost:11434')
        self.LLM_MODEL         = 'llama3.2:3b'
        self.LLM_TIMEOUT       = 30          # seconds per request
        self.LLM_MAX_RETRIES   = 3
        self.LLM_BATCH_SIZE    = 10          # Elements per classification batch

        # ── Traversal ─────────────────────────────────────────────────────────
        self.MAX_DEPTH         = 15
        self.MAX_TOTAL_ACTIONS = 50_000
        self.MAX_SCROLL_PAGES  = 20          # Per scrollable container
        self.FLAP_THRESHOLD    = 3           # Max times state re-added to frontier

        # ── Timing ───────────────────────────────────────────────────────────
        self.UI_STABLE_TIMEOUT  = 5.0        # seconds
        self.UI_STABLE_INTERVAL = 0.3        # seconds between polls
        self.LOADING_WAIT_MAX   = 30         # seconds
        self.ANIMATION_WAIT_MS  = 400        # milliseconds
        self.TOAST_WAIT_MS      = 2500       # milliseconds
        self.ACTION_DELAY_MS    = 200        # pause between actions

        # ── Safe swipe margins (pixels from screen edge) ──────────────────────
        self.SWIPE_TOP_MARGIN    = 60        # Prevents notification panel pull
        self.SWIPE_BOTTOM_MARGIN = 60        # Prevents Android nav gesture
        self.SWIPE_RIGHT_MARGIN  = 40        # Prevents Samsung Edge panel

        # ── Navigation ───────────────────────────────────────────────────────
        self.BACK_NAV_RETRIES    = 3

        # ── Session ──────────────────────────────────────────────────────────
        self.TEST_MODE             = mode       # 'normal' | 'first_run'
        self.VERIFY_SAMSUNG_ACCOUNT = True
        self.BLOCK_ADS             = True
        self.LOCK_ORIENTATION      = True
        self.TARGET_ORIENTATION    = 'portrait' # 'portrait' | 'landscape' | 'both'
        self.DEX_HANDLING          = 'skip'     # 'skip' | 'force'

        # ── Samsung auth (use env vars — never hardcode in code) ──────────────
        self.SAMSUNG_TEST_EMAIL    = os.getenv('SAMSUNG_TEST_EMAIL', '')
        self.SAMSUNG_TEST_PASSWORD = os.getenv('SAMSUNG_TEST_PASSWORD', '')

        # ── Paths ─────────────────────────────────────────────────────────────
        self.DB_PATH          = db
        self.OUTPUT_DIR       = output
        self.SEED_STATES_PATH = './seeds/seed_states.json'
        self.SCREENSHOT_DIR   = './data/screenshots'

        # ── Samsung packages to never interact with ───────────────────────────
        self.EXCLUDED_PACKAGES = {
            'com.samsung.android.app.spage',
            'com.samsung.android.adservice',
            'com.samsung.android.bixby.agent',
        }

        # ── Permitted system packages (permission dialogs, crashes, etc.) ─────
        self.SYSTEM_DIALOG_PACKAGES = {
            'com.android.permissioncontroller',
            'android',
            'com.android.systemui',
        }
```

---

## 19. Master Decision Tree

Every element goes through this pipeline in `_process_element()` before any
action executes. No step can be skipped or reordered.

```
INPUT: (state_fp, element, classification)
│
├─ CHECK 1 — Triple deduplication (DB lookup)
│    triple_key = "{state_fp}::{element_id}::{action_type}"
│    if db.triple_is_done(triple_key) → RETURN (already covered)
│
├─ CHECK 2 — Excluded package
│    if element.package in cfg.EXCLUDED_PACKAGES → mark 'excluded_package' → RETURN
│
├─ CHECK 3 — Hard destructive blocklist (deterministic, no LLM)
│    if is_blocklisted(element, activity) → mark 'blocklisted' → log → RETURN
│
├─ CHECK 4 — Destructive activity screen
│    if any(blocked in activity for blocked in DESTRUCTIVE_ACTIVITY_BLOCKLIST)
│    → mark all elements on this screen 'blocklisted' → RETURN
│
├─ CHECK 5 — Visibility (bounds check)
│    if not _element_is_visible(element) → mark 'invisible' → RETURN
│
├─ CHECK 6 — Depth limit
│    if graph.get_depth(state_fp) >= cfg.MAX_DEPTH → mark 'depth_exceeded' → RETURN
│
├─ CHECK 7 — Global action budget
│    self.action_budget -= 1
│    if self.action_budget <= 0 → log 'budget_exhausted' → return from run()
│
├─ CHECK 8 — Loading state
│    if wait_for_loading() returns False (timeout) → mark 'timeout' → RETURN
│
├─ CHECK 9 — Animation state
│    wait_for_animation()  (blocking wait, max 3 iterations)
│
├─ ROUTE — By element type
│    STATEFUL   → stateful.execute_stateful_sequence() → mark 'done' → RETURN
│    DESTRUCTIVE (LLM-classified) → checkpoint.save()
│                                 → destructive.execute_with_guard()
│                                 → checkpoint.rollback()
│                                 → mark 'done' → RETURN
│    CONDITIONAL → _fulfill_precondition() → if fails: mark 'skipped' → RETURN
│    DEAD       → mark 'dead' → RETURN
│    AUTH_GATE  → attempt auto-auth → if fails: mark 'auth_gate' → RETURN
│    GESTURE_ONLY / NAVIGATIONAL → continue to EXECUTE below
│
├─ EXECUTE — Perform gesture via _execute_gesture()
│
├─ POST 1 — App foreground check
│    if not is_app_foreground() → handle_exit_app() → if unrecoverable: RETURN
│
├─ POST 2 — Anomaly detection
│    anomaly = detect_anomaly(before_shot, after_shot, before_tree, after_tree)
│    if anomaly != 'none' → handle_anomaly()
│                         → if unrecoverable: mark 'anomaly_{type}' → RETURN
│
├─ POST 3 — No-op check
│    if images_are_identical(before_shot, after_shot) → mark 'no_op' → RETURN
│    if new_fp == state_fp → mark 'no_op', add cycle edge → RETURN
│
├─ POST 4 — Fingerprint new state
│    new_fp = compute_fingerprint(activity, tree, orientation)
│
├─ POST 5 — Back-edge check
│    if new_fp in self.visited → add back_edge to graph → mark 'done' → RETURN
│
├─ POST 6 — Register new state
│    if new_fp not in graph → add_state() + db.insert_state()
│    graph.add_transition()
│    frontier.append(new_fp)
│    db.increment_frontier_count(new_fp)
│
├─ POST 7 — Return to parent state
│    navigation.back_navigate(device, state_fp, graph, db, cfg)
│
└─ mark triple 'done' → RETURN new_fp
```

---

## 20. LLM Prompt Templates

### `oracle/prompts.py`

Store all prompts as constants. Never construct prompts inline in other modules.

```python
PROMPT_CLASSIFY_ELEMENTS = {
    "system": """You are a UI testing agent analyzing Samsung Android app screens.
Classify each UI element. Respond ONLY with a valid JSON array. No markdown. No explanation.

Element types:
- navigational: tapping opens a new screen
- stateful: mutates local UI state without navigating (calculator keys, toggles, text fields)
- destructive: data-altering action (delete, clear, remove, format)
- gesture_only: requires swipe/pinch/drag — not a standard tap
- conditional: currently disabled; requires a precondition to enable
- dead: visible but never interactive
- auth_gate: leads to login, biometric, or Samsung Account screen

Action types: tap | long_press | swipe_left | swipe_right | swipe_up | swipe_down |
              pinch_in | pinch_out | drag | type_text | toggle | select_option

Rules:
- Digit/operator buttons (0-9, +, -, ×, ÷, =) in calculator-like UIs → ALWAYS stateful
- class=Switch/CheckBox/RadioButton/ToggleButton → stateful, action=toggle
- class=EditText → stateful, action=type_text
- class=SeekBar → stateful, action=swipe_right
- text contains delete/remove/clear/erase/format → destructive
- enabled=false with no visible precondition → dead
- enabled=false with visible related form fields → conditional
- leads to Samsung Account / Google sign-in → auth_gate
- confidence < 0.6 → default to navigational + tap""",

    "user": """Elements to classify:
{elements_json}

Return a JSON array. One object per element. Required keys:
element_id, element_type, action_type, reset_mechanism (resource_id string or null),
precondition_steps (array of {{element_id, action, value}} or []),
input_value (string or null), confidence (0.0-1.0)"""
}

PROMPT_DETECT_ANOMALY = {
    "system": """You are analyzing a Samsung Android app screenshot for UI anomalies.
Respond ONLY with a valid JSON object. No markdown. No explanation.""",

    "user": """App: {app_name}
Action performed: {action_type} on "{element_label}"

Is any of the following present in the screenshot?
- Bixby assistant overlay (bixby logo or bixby header visible)
- Samsung Edge panel (narrow panel sliding from right edge)
- Confirmation dialog ("Are you sure?", "This will delete...", "Cancel/OK" buttons)
- Samsung Account / Google sign-in screen
- Advertisement overlay

Respond:
{{
  "anomaly_detected": true/false,
  "anomaly_type": "none" | "bixby_intercept" | "edge_panel" |
                  "confirmation_dialog" | "auth_wall" | "advertisement" | "other",
  "description": "brief description if anomaly detected, else null",
  "dismiss_action": "what to tap to dismiss, or null"
}}"""
}

PROMPT_FIND_RESET_MECHANISM = {
    "system": """You are analyzing a Samsung Android app screen.
Find the element that resets or clears the stateful element's current value.
Respond ONLY with a valid JSON object. No markdown.""",

    "user": """App: {app_name}
Screen: {activity_name}
Stateful element needing reset: "{element_label}" (class: {element_class})

All elements on screen:
{elements_json}

Find a button that would CLEAR or RESET the stateful element.
Look for: AC, C, CE, Clear, Cancel, Reset, Delete, ✕, ×, Backspace, CLR

{{
  "reset_element_id": "resource_id of reset element, or null",
  "reset_method": "button_click" | "press_back" | "clear_text" | "none",
  "confidence": 0.0-1.0
}}"""
}

PROMPT_SEMANTIC_DEDUPLICATION = {
    "system": """You are determining whether two Android screens show the SAME UI with
different data, or GENUINELY DIFFERENT screens. Respond ONLY with valid JSON. No markdown.""",

    "user": """App: {app_name}

Screen A — Activity: {activity_a}
Elements: {elements_a_json}

Screen B — Activity: {activity_b}
Elements: {elements_b_json}

Same screen with different content (e.g. same grid layout, different items)?
Or different screens with different functionality?

{{
  "verdict": "same" | "different",
  "reason": "one sentence",
  "confidence": 0.0-1.0
}}"""
}

PROMPT_IDENTIFY_PRECONDITION = {
    "system": """You are analyzing a Samsung Android app screen to determine what must happen
before a disabled element can become enabled. Respond ONLY with valid JSON. No markdown.""",

    "user": """App: {app_name}
Screen: {activity_name}
Disabled element: "{element_label}" (resource_id: {resource_id})

All elements visible:
{elements_json}

What must the user do to enable this element?

{{
  "precondition_found": true/false,
  "steps": [
    {{
      "element_id": "resource_id of element to interact with",
      "action": "type_text | tap | toggle | select_option",
      "value": "value if applicable, else null"
    }}
  ],
  "confidence": 0.0-1.0
}}"""
}

PROMPT_GENERATE_INPUT_VALUE = {
    "system": """You are generating a valid test input value for a Samsung Android app text field.
Respond ONLY with a plain string — the value to type. No JSON. No explanation.""",

    "user": """App: {app_name}
Field label: "{field_label}"
resource_id: {resource_id}
Hint text: "{hint_text}"
Keyboard type: {input_type}

Generate ONE realistic test value for this field.
Examples: email → 'test@example.com', phone → '9876543210', name → 'Test User',
          age → '25', city → 'Seoul', PIN → '1234'"""
}
```

---

## 21. Known Samsung App Quirks

Handle each of these before the agent attempts to test the relevant app.

| App | Quirk | Handler |
|---|---|---|
| **Camera** | Volume button triggers shutter (physical key action) | `test_physical_buttons()` — test KEYCODE_VOLUME_DOWN |
| **Camera** | Mode selector is a swipe carousel, not tappable tabs | Classify as GESTURE_ONLY → swipe_left / swipe_right |
| **Camera** | Pro mode sliders are SeekBars, not standard controls | Classify as stateful, action=swipe |
| **Camera** | Timer countdown blocks all interaction for 3–10s | `wait_for_loading()` with extended timeout |
| **Gallery** | Pinch-to-zoom on photo — no `clickable=true` in tree | OpenCV detects ImageView → pinch_in / pinch_out |
| **Gallery** | Shared Albums tab empty without network or Samsung account | Run with verified account; separate offline pass |
| **Calculator** | Display is TextView — cannot inject text via set_text | Stateful sequence only (tap digit buttons) |
| **Calculator** | Memory buttons (M+, M-, MR, MC) are stateful | Include in stateful sequence; MC to reset memory |
| **Settings** | Search bar navigates to a new Activity (not a dialog) | Treat as NAVIGATIONAL + TYPE_TEXT after navigation |
| **Settings** | Some entries appear only for specific device models | Fingerprint discrepancy between devices is expected |
| **Samsung Health** | Workout recording screen needs GPS + motion sensor | `grant_all_permissions()` before session starts |
| **Samsung Health** | Heart rate reader blocks for 15–30s (sensor warmup) | `wait_for_loading()` with 45s timeout override |
| **Samsung Pay** | Purchase flow requires registered payment method | Seed state with enrolled test card; never attempt purchase |
| **Samsung Pay** | NFC tap simulation not possible via ADB | Mark NFC-triggered flows as `gesture_only` → skip |
| **Galaxy Store** | Paid app install requires billing confirmation | Blocklist 'Buy', 'Purchase', 'Subscribe' button text |
| **Galaxy Store** | App reviews section is an infinite scroll WebView | Cap at MAX_SCROLL_PAGES; classify WebView as gesture_only |
| **SmartThings** | Requires physical devices paired for most features | Seed state with mock/virtual device; or mark as auth_gated |
| **Samsung Internet** | Ad slots change resource_ids on every page load | Disable ad service before testing; block SAMSUNG_AD_PACKAGES |
| **Samsung Internet** | Tab bar shows count badge (dynamic number) | Exclude badge resource_id from fingerprint |
| **Bixby** | Long-press side key opens Bixby on Galaxy S/Z series | Never long-press KEYCODE_ASSIST; use tap only |
| **Edge Panel** | Right-edge swipe opens panel from any app screen | swipe_safe() — reject swipes starting within SWIPE_RIGHT_MARGIN |
| **Secure Folder** | Separate Knox authentication required | Separate session with Knox credentials; never mix with main session |
| **One UI Home** | Widget resize handles appear on long-press → draggable | Classify as GESTURE_ONLY + DRAG for home screen items |
| **Notifications** | Pull-down from top opens notification panel | swipe_safe() — reject swipes starting within SWIPE_TOP_MARGIN |
| **Split Screen** | Recent apps button held → split screen mode triggers | Never long-press KEYCODE_APP_SWITCH |

---

## 22. Dependencies & Setup

### `requirements.txt`

```
uiautomator2>=2.16.22
opencv-python>=4.9.0
Pillow>=10.3.0
imagehash>=4.3.1
networkx>=3.3
requests>=2.31.0
click>=8.1.7
rich>=13.7.0
pytest>=8.1.0
```

### Ollama setup

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull the required model
ollama pull llama3.2:3b

# Verify Ollama is running
curl http://localhost:11434/api/tags
```

### ADB / device setup

```bash
# Enable Developer Options on Samsung device:
# Settings → About phone → Software information → tap Build number 7 times

# Enable USB debugging:
# Settings → Developer options → USB debugging → ON

# Enable USB debugging (Security settings) if prompted:
# Settings → Developer options → USB debugging (Security settings) → ON

# Verify device is connected and authorized
adb devices
# Expected: <serial>    device

# Grant UIAutomator permissions (auto-handled by uiautomator2)
python -m uiautomator2 init

# Verify agent connection
python -c "import uiautomator2 as u2; d = u2.connect('<serial>'); print(d.info)"
```

### Running a session

```bash
# Standard test session
python main.py \
  --package com.samsung.android.app.camera \
  --serial emulator-5554 \
  --mode normal \
  --output ./output/camera_run_1

# First-run onboarding test (clears app data first)
python main.py \
  --package com.samsung.android.app.camera \
  --serial emulator-5554 \
  --mode first_run \
  --output ./output/camera_firstrun

# Resume a crashed session
python main.py \
  --package com.samsung.android.app.camera \
  --serial emulator-5554 \
  --resume <session_id_from_db>

# Environment variables for Samsung account credentials
export SAMSUNG_TEST_EMAIL="test@yourdomain.com"
export SAMSUNG_TEST_PASSWORD="your_test_password"
```

### Seed states format (`seeds/seed_states.json`)

```json
[
  {
    "label": "Samsung Pay — card enrolled",
    "package": "com.samsung.android.samsung.pay",
    "description": "Samsung Pay with a test Visa card pre-enrolled",
    "prerequisites": [
      "Manually enroll a test card before session",
      "Samsung Account must be authenticated",
      "Biometric (fingerprint) must be enrolled"
    ],
    "entry_action": {
      "type": "launch",
      "package": "com.samsung.android.samsung.pay"
    }
  },
  {
    "label": "Samsung Health — setup complete",
    "package": "com.samsung.android.app.health",
    "description": "Health app with profile, age verification, and step tracking enabled",
    "prerequisites": [
      "Complete Health onboarding manually",
      "Grant all permissions"
    ],
    "entry_action": {
      "type": "launch",
      "package": "com.samsung.android.app.health"
    }
  },
  {
    "label": "SmartThings — virtual device added",
    "package": "com.samsung.android.app.smartthings",
    "description": "SmartThings with one virtual switch device added",
    "prerequisites": [
      "Add a virtual SmartThings device from the developer console"
    ],
    "entry_action": {
      "type": "launch",
      "package": "com.samsung.android.app.smartthings"
    }
  }
]
```

---

*End of specification.*

*Every module, class, function, data structure, SQL schema, and prompt needed
to implement the agent is defined above. Build in the order given in the
Table of Contents. Test each layer independently before integrating.*
