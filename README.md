# Samsung UI Agent

A compact Android UI traversal agent built from `samsung_ui_agent_spec.md`.
It uses `uiautomator2` for hierarchy/actions, `adb` for process, activity,
permission, and shell-level device control, and a local Ollama model for action
planning.

## What was corrected from the spec

- Perfect "no missed elements" coverage is not a realistic guarantee for
  dynamic Android apps. This project guarantees bounded traversal and that a
  `(state, element, action)` triple is recorded once per session.
- Linux-only examples such as `adb shell ... | grep ...` were replaced with
  Python parsing of raw ADB output, so it works from Windows PowerShell too.
- Destructive actions are blocked by default. The agent logs them instead of
  tapping delete, buy, reset, remove, format, or similar controls.
- The local LLM plans only from candidate IDs. Safety checks, triple dedupe,
  depth limits, and destructive blocking are still deterministic Python code.
- OpenCV and NetworkX were left out of the core. The graph is a small in-memory
  state/transition model mirrored to SQLite.
- Traversal is depth-limited and action-budget-limited, so loops terminate.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uiautomator2 init
adb devices
ollama pull qwen3:4b
```

Enable USB debugging on the Samsung device and confirm `adb devices` shows the
device as `device`, not `unauthorized`.

## Run

```powershell
python -m samsung_ui_agent --package com.sec.android.app.camera --serial <serial>
```

Useful options:

```powershell
python -m samsung_ui_agent `
  --package com.sec.android.app.camera `
  --serial <serial> `
  --output .\output\camera_run `
  --max-depth 3 `
  --max-actions 150 `
  --auto-grant-permissions
```

By default each screen sends concise data to local Ollama at
`http://localhost:11434` using `qwen3:4b`:

- current fingerprint, activity, orientation, and depth
- compact graph summary with recent states and transitions
- available candidate IDs with label, class, resource ID, action type, and bounds
- remaining action budget
- compact SQLite coverage memory: global status counts, current-state status
  counts, visited activities, and a short recent-test list

The model returns one candidate ID. The agent then applies the deterministic
guard pipeline before executing anything.

The model is not expected to remember the full run in its context window. Exact
tested history lives in `session.sqlite`; the prompt only gets a bounded summary
plus untested candidates for the current state. Tune the prompt budget with:

```powershell
python -m samsung_ui_agent --package <package> --serial <serial> `
  --ollama-context-chars 12000 `
  --ollama-max-candidates 20
```

Run without LLM planning:

```powershell
python -m samsung_ui_agent --package <package> --serial <serial> --no-ollama
```

Use another local model or endpoint:

```powershell
python -m samsung_ui_agent --package <package> --serial <serial> `
  --ollama-model qwen3:4b `
  --ollama-url http://localhost:11434
```

First-run mode clears app data before launch:

```powershell
python -m samsung_ui_agent --package <package> --serial <serial> --mode first_run
```

Reports are written to the output directory:

- `session.sqlite`
- `summary.json`
- `graph.json`
- `report.html`
- `screenshots/`

## Safety defaults

The agent blocks destructive labels and risky activities by default. You can pass
`--allow-destructive` for a controlled test device, but the hard blocklist still
blocks the most dangerous activity names.

## Dynamic screen handling

The fingerprinting layer ignores common volatile content:

- clocks, dates, relative times, percentages, prices, file sizes, long IDs
- non-interactive feed/list text that changes between refreshes
- ad, promo, sponsored, badge, count, timestamp, and progress resource IDs
- tiny layout shifts from animations or refreshes

Traversal also canonicalizes near-duplicate fingerprints. If the activity,
orientation, layout shape, and stable labels match an already-known state, the
agent reuses that canonical state instead of expanding a fake new graph node.

## Project layout

```text
samsung_ui_agent/
  controller/   uiautomator2 and ADB device control
  engine/       traversal, graph, fingerprinting, classification
  oracle/       Ollama prompt/client/decision code
  persistence/  SQLite storage
  reporter/     JSON and HTML reports
  safety/       destructive-action guards
```
