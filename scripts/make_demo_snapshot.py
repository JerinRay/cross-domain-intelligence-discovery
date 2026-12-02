"""
Pack the current results into demo/ so a hosted copy of the dashboard (Streamlit Community
Cloud, Render, a Docker image) works without the raw Olist data or a pipeline run.

    python scripts/make_demo_snapshot.py              # then: git add demo && git commit

What goes in: the pipeline report, anomaly results and reasons, graph intelligence, discovery
and evaluation reports, the self-evolving graph state and the processed datasets. Large files
that a demo does not need (the full graph JSON export) are left out, and every file must stay
under GitHub's 100 MB limit. On start-up the dashboard copies demo/ into place when logs/ is
missing (frontend/components/demo_data.py).
"""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
FILE_LIMIT_MB = 95          # GitHub rejects files over 100 MB
TOTAL_WARN_MB = 300

INCLUDE = [
    "logs/pipeline/*.json", "logs/pipeline/*.csv",
    "logs/graph_intelligence/*",
    "logs/cross_domain/*.json", "logs/evaluation/*", "logs/ingestion/*.json",
    "logs/community_report.json", "logs/knowledge_graph_search.sqlite",
    "knowledge_base/*.json", "knowledge_base/uploads/**/*",
    "datasets/processed/**/*.parquet",
]
SKIP_NAMES = {"olist_knowledge_graph_day11.json"}       # full graph export: large and not used by the dashboard


def collect():
    files = []
    for pattern in INCLUDE:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file() and path.name not in SKIP_NAMES:
                files.append(path)
    files = list(dict.fromkeys(files))
    processed = ROOT / "datasets" / "processed"
    # an old copy of an Olist table directly in processed/ when processed/olist/ has it: the pipeline,
    # the graph and the dashboard all read processed/olist/, so the second copy only doubles the size
    files = [f for f in files
             if not (f.parent == processed and f.name.startswith(("olist_", "product_category"))
                     and (processed / "olist" / f.name).exists())]
    # only the newest cross-domain scan is read by the dashboard and the assistant
    scans = sorted((f for f in files if f.name.startswith("cross_domain_report_")), key=lambda f: f.name)
    files = [f for f in files if f not in scans[:-1]]
    return files


def main():
    if not (ROOT / "logs" / "pipeline" / "pipeline_execution_report.json").exists():
        sys.exit("No pipeline results found. Run the pipeline first: python -m src.pipeline.run")
    files = collect()
    if DEMO.exists():
        shutil.rmtree(DEMO)
    kept, skipped, total = [], [], 0
    for path in files:
        size_mb = path.stat().st_size / 1024 / 1024
        rel = path.relative_to(ROOT)
        if size_mb > FILE_LIMIT_MB:
            skipped.append((str(rel), size_mb))
            continue
        target = DEMO / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        kept.append({"path": str(rel).replace("\\", "/"), "mb": round(size_mb, 2)})
        total += size_mb
    (DEMO / "MANIFEST.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(), "files": kept,
        "skipped_too_large": [{"path": p, "mb": round(m, 1)} for p, m in skipped]}, indent=2))

    print(f"Demo snapshot: {len(kept)} files, {total:.1f} MB -> {DEMO.relative_to(ROOT)}/")
    for item in sorted(kept, key=lambda x: -x["mb"])[:8]:
        print(f"  {item['mb']:>7.1f} MB  {item['path']}")
    for path, size in skipped:
        print(f"  SKIPPED ({size:.0f} MB, over GitHub's limit): {path}")
    if skipped:
        print("  The dashboard works without these; only the features that need them are switched off.")
    if total > TOTAL_WARN_MB:
        print(f"\nWarning: {total:.0f} MB is large for a Git repository. Consider Git LFS or removing "
              "datasets/processed/olist/olist_geolocation_dataset.parquet from demo/.")
    print("\nNext: git add demo && git commit -m \"Add demo snapshot\" && git push")


if __name__ == "__main__":
    main()
