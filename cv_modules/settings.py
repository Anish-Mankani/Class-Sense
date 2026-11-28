"""Live settings shared by the server and the attention logic. Saved to data/settings.json."""
import json
from pathlib import Path

FILE = Path("data/settings.json")
DEFAULTS = {"mode": "normal", "looking_away_seconds": 1.5, "head_down_seconds": 3.0,
            "paper_head_down_seconds": 20.0, "writing_sensitivity": 0.12,
            "hand_raise_enabled": True, "phone_conf": 0.7}
LIMITS = {"looking_away_seconds": (0.5, 10), "head_down_seconds": (1, 60),
          "paper_head_down_seconds": (3, 120), "writing_sensitivity": (0.03, 0.5),
          "phone_conf": (0.2, 0.95)}
SETTINGS = dict(DEFAULTS)


def _load():
    try:
        saved = json.loads(FILE.read_text())
        for k in DEFAULTS:
            if k in saved:
                SETTINGS[k] = saved[k]
    except (OSError, ValueError):
        pass


def update_settings(changes):
    for k, v in changes.items():
        if k not in DEFAULTS:
            continue
        if k == "mode":
            if v in ("normal", "paper"):
                SETTINGS[k] = v
        elif k == "hand_raise_enabled":
            SETTINGS[k] = bool(v)
        else:
            lo, hi = LIMITS[k]
            try:
                SETTINGS[k] = max(lo, min(hi, float(v)))
            except (TypeError, ValueError):
                pass
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(SETTINGS, indent=2))
    return dict(SETTINGS)


def head_down_delay():
    """Seconds of head-down with no hand seen before it counts as head down."""
    return SETTINGS["paper_head_down_seconds"] if SETTINGS["mode"] == "paper" else SETTINGS["head_down_seconds"]


_load()
