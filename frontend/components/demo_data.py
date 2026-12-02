"""Load the demo snapshot on a hosted copy of the dashboard.

When the app starts without pipeline results (a fresh Streamlit Cloud or Docker deploy) and
a demo/ folder made by scripts/make_demo_snapshot.py exists, its files are copied into place
(logs/, datasets/processed/, knowledge_base/). Existing files are never overwritten, so a
local project with real results is left untouched.
"""
import json
import shutil
from pathlib import Path

MARKER = "logs/pipeline/pipeline_execution_report.json"


def ensure_demo_data(root):
    """Returns True when demo data was copied in (or was copied in on an earlier start)."""
    root = Path(root)
    demo = root / "demo"
    if (root / MARKER).exists():
        return (root / "logs" / ".demo_snapshot").exists()
    if not (demo / "MANIFEST.json").exists():
        return False
    try:
        manifest = json.loads((demo / "MANIFEST.json").read_text())
    except Exception:
        return False
    for item in manifest.get("files", []):
        src, dst = demo / item["path"], root / item["path"]
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    (root / "logs").mkdir(exist_ok=True)
    (root / "logs" / ".demo_snapshot").write_text(manifest.get("created_at", ""))
    return True
