"""Standalone, offline 3D studio for habit spatial and /spatial."""

from __future__ import annotations

import json
from pathlib import Path

from .ui_assets import RTRVR_MARK

__all__ = ["render_spatial_studio_html"]

_ASSETS = Path(__file__).with_name("spatial")


SPATIAL_EXAMPLES = {
    "cx5_aero_vehicle": {
        "prompt": "Drop the hood lip by 11 mm to start. Adjust the wheel curtains and spoiler to reduce drag. Keep radiator airflow at least 1.48 kg/s.",
        "pins": [
            ["zone_nose", [211.107, -239.68, 842.463]],
            ["zone_wheels", [811.873, -935.6, 476.083]],
            ["zone_spoiler", [4080.25, -431.667, 1538.657]],
        ],
    },
    "axial_crash_can": {
        "prompt": "Use trigger beads to absorb more energy. Keep peak force under 82 kN, mass under 410 g and wall thickness at least 1.8 mm. Protect the M8 flange.",
        "pins": [
            ["zone_trigger_beads", [50.67, -34.803, 24.27]],
            ["zone_crush_tube", [155.62, -31.623, 26.457]],
            ["zone_flange_mount", [9.05, -46.647, 22.433]],
        ],
    },
    "cantilever_actuator_bracket": {
        "prompt": "Lighten the web and reinforce the root gusset. Keep the safety factor at least 2.4 and wall thickness at least 2.4 mm.",
        "pins": [
            ["zone_fillet_gusset", [2.427, -7.397, 15.504]],
            ["zone_arm_web", [46.0, -3.753, 4.942]],
        ],
    },
}


def render_spatial_studio_html(initial_bootstrap_json: str = "{}") -> str:
    """Embed bootstrap data inside an XSS-inert `<script type="application/json">` block."""
    try:
        parsed = json.loads(initial_bootstrap_json)
        if isinstance(parsed, dict) and parsed.get("initial_campaign"):
            parsed.setdefault("examples", SPATIAL_EXAMPLES)
        payload = json.dumps(parsed, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError, RecursionError):
        payload = "{}"
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    # Inline local assets so a single response contains the entire studio.
    page = (_ASSETS / "studio.html").read_text(encoding="utf-8")
    page = page.replace("<!-- rtrvr mark -->", RTRVR_MARK, 1)
    for name in ("studio.css", "viewport.js", "studio.js", "capture.js"):
        page = page.replace(f"/* {name} */", (_ASSETS / name).read_text(encoding="utf-8"), 1)
    return page.replace("__SPATIAL_BOOTSTRAP_JSON__", payload, 1)
