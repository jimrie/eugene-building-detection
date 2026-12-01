"""Upload pre-labeled training crops to a Roboflow project.

  python src/roboflow_upload.py --list                 # list projects in your workspace
  python src/roboflow_upload.py --project <slug>       # upload data/train/upload/*
  python src/roboflow_upload.py --project <slug> --dry-run
  python src/roboflow_upload.py --project <slug> --versions   # list dataset versions

Each crop is uploaded with its COCO annotation file. Every 5th crop (by name)
goes to valid, the rest to train. Crops with no buildings are skipped.
Uploaded names are recorded in data/train/uploaded.json so a re-run never
uploads the same image twice.

Needs ROBOFLOW_API_KEY and ROBOFLOW_MODEL_ID (workspace/...) in .env.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
UPLOAD = ROOT / "data" / "train" / "upload"
LEDGER = ROOT / "data" / "train" / "uploaded.json"
API = "https://api.roboflow.com"
BATCH = "eugene-osip-2024-prelabeled"


def split_for(name: str, labelled: list[str]) -> str:
    """Every 5th labelled crop (by name order) goes to valid, the rest to train."""
    return "valid" if labelled.index(name) % 5 == 4 else "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--project")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--versions", action="store_true", help="list dataset versions and trained models")
    a = ap.parse_args()

    load_dotenv(ROOT / ".env")
    key = os.getenv("ROBOFLOW_API_KEY")
    workspace = (os.getenv("ROBOFLOW_MODEL_ID") or "").split("/")[0]
    if not key or not workspace:
        sys.exit("Set ROBOFLOW_API_KEY and ROBOFLOW_MODEL_ID in .env.")

    if a.list:
        r = requests.get(f"{API}/{workspace}", params={"api_key": key}, timeout=60)
        r.raise_for_status()
        for p in r.json().get("workspace", {}).get("projects", []):
            print(f"{p.get('id')}  type={p.get('type')}  images={p.get('images')}  "
                  f"versions={p.get('versions')}  classes={list((p.get('classes') or {}).keys())}")
        return
    if not a.project:
        sys.exit("Pass --project <slug> (see --list).")
    if a.versions:
        r = requests.get(f"{API}/{workspace}/{a.project}", params={"api_key": key}, timeout=60)
        r.raise_for_status()
        for v in r.json().get("versions", []):
            print(f"{v.get('id')}  images={v.get('images')}  splits={v.get('splits')}")
            for k, val in v.items():
                if "model" in k.lower() or "train" in k.lower():
                    print(f"    {k}: {json.dumps(val)[:600]}")
        return

    done = set(json.loads(LEDGER.read_text())) if LEDGER.exists() else set()
    labelled = [f.stem for f in sorted(UPLOAD.glob("*.json"))
                if json.loads(f.read_text())["annotations"]]
    for ann_file in sorted(UPLOAD.glob("*.json")):
        name = ann_file.stem
        coco = json.loads(ann_file.read_text())
        if not coco["annotations"]:
            print(f"{name}: no buildings, skipped")
            continue
        if name in done:
            print(f"{name}: already uploaded")
            continue
        split = split_for(name, labelled)
        if a.dry_run:
            print(f"{name}: would upload to {split} with {len(coco['annotations'])} outlines")
            continue
        with open(UPLOAD / f"{name}.jpg", "rb") as f:
            r = requests.post(f"{API}/dataset/{a.project}/upload",
                              params={"api_key": key, "name": f"{name}.jpg",
                                      "split": split, "batch": BATCH},
                              files={"file": f}, timeout=120)
        if not r.ok or "id" not in r.json():
            sys.exit(f"{name}: image upload failed: {r.status_code} {r.text[:300]}")
        image_id = r.json()["id"]
        r = requests.post(f"{API}/dataset/{a.project}/annotate/{image_id}",
                          params={"api_key": key, "name": ann_file.name},
                          data=ann_file.read_text(), headers={"Content-Type": "text/plain"},
                          timeout=120)
        if not r.ok:
            sys.exit(f"{name}: annotation upload failed: {r.status_code} {r.text[:300]}")
        done.add(name)
        LEDGER.write_text(json.dumps(sorted(done), indent=1))
        print(f"{name}: uploaded to {split} ({len(coco['annotations'])} outlines)")


if __name__ == "__main__":
    main()
