"""Render the self-contained 5-tab interactive GS Macro Regime & TAA HTML dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from jinja2 import Environment, FileSystemLoader

from gs_macro_taa.config import DIST_DIR, TEMPLATES_DIR


def render_dashboard(payload: Dict[str, Any], out_dir: Path = DIST_DIR) -> Path:
    """Render standalone HTML dashboard into dist/index.html and dist/gs_macro_taa_dashboard.html."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)), autoescape=False)
    template = env.get_template("dashboard.html")
    # Escape </script> safely inside embedded JSON
    payload_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = template.render(
        payload_json=payload_json,
        as_of_date=payload.get("as_of_date", ""),
        generated_at_utc=payload.get("generated_at_utc", ""),
        regime_name=payload.get("current_regime", {}).get("name", ""),
    )
    index_path = out_dir / "index.html"
    named_path = out_dir / "gs_macro_taa_dashboard.html"
    index_path.write_text(html, encoding="utf-8")
    named_path.write_text(html, encoding="utf-8")
    return index_path
