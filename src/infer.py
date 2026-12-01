"""Run the Roboflow building-segmentation model over each tile in overlapping crops.

For each tile:
  1. Slice into CROP x CROP pixel crops with OVERLAP pixels of overlap.
  2. Send each crop to the Roboflow hosted inference API (raw responses are
     cached per model in results/cache/<model>/ so re-runs don't spend API
     credits, and a new model version never reuses an old model's answers).
  3. Shift each predicted outline from crop pixels to tile pixels, then to UTM.
  4. Merge outlines from neighbouring crops that cover the same building
     across a seam.
Writes results/predictions/<tile>.geojson.

Needs ROBOFLOW_API_KEY and ROBOFLOW_MODEL_ID in a .env file (see .env.example).
"""

import base64
import io
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import requests
from dotenv import load_dotenv
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
TILES_DIR = ROOT / "data" / "tiles"
CACHE_DIR = ROOT / "results" / "cache"
RUN_DIR = ROOT / "results" / os.getenv("RUN", "")  # RUN=v2 keeps a second model's output separate
OUT_DIR = RUN_DIR / "predictions"
API_URL = "https://serverless.roboflow.com/{model_id}"

CROP = 512            # close to the scale the model was trained at
OVERLAP = 64          # lets buildings on a seam appear whole in at least one crop
MIN_CONFIDENCE = 0.4
SEAM_MERGE_RATIO = float(os.getenv("SEAM_MERGE_RATIO", "0.2"))  # merge if overlap covers >this share of the smaller outline


def crop_starts(size: int) -> list[int]:
    stride = CROP - OVERLAP
    starts = list(range(0, max(size - CROP, 0), stride))
    starts.append(max(size - CROP, 0))
    return sorted(set(starts))


def predict(img: Image.Image, cache_file: Path, api_key: str, model_id: str) -> dict:
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    resp = requests.post(
        API_URL.format(model_id=model_id),
        params={"api_key": api_key},
        data=base64.b64encode(buf.getvalue()),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=120,
    )
    if not resp.ok:
        sys.exit(f"Roboflow API error {resp.status_code}: {resp.text[:500]}")
    result = resp.json()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(result))
    return result


def merge_across_seams(records: list[dict]) -> list[Polygon]:
    """Union outlines from *different* crops that overlap enough to be one building."""
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            a, b = records[i], records[j]
            if a["crop"] == b["crop"] or not a["geom"].intersects(b["geom"]):
                continue
            inter = a["geom"].intersection(b["geom"]).area
            if inter / min(a["geom"].area, b["geom"].area) > SEAM_MERGE_RATIO:
                parent[find(i)] = find(j)

    groups: dict[int, list[Polygon]] = {}
    for i, rec in enumerate(records):
        groups.setdefault(find(i), []).append(rec["geom"])
    merged = []
    for geoms in groups.values():
        u = unary_union(geoms)
        merged.extend(u.geoms if u.geom_type == "MultiPolygon" else [u])
    return merged


def detect_tile(tile: Image.Image, t: dict, cache_dir: Path, api_key: str, model_id: str):
    """Run the model over a whole tile in overlapping crops. Returns (outlines in UTM, raw count)."""
    records = []
    for y0 in crop_starts(t["height"]):
        for x0 in crop_starts(t["width"]):
            crop = tile.crop((x0, y0, x0 + CROP, y0 + CROP))
            result = predict(crop, cache_dir / f"crop_{x0}_{y0}.json", api_key, model_id)
            for p in result.get("predictions", []):
                pts = p.get("points") or []
                if p.get("confidence", 0) < MIN_CONFIDENCE or len(pts) < 3:
                    continue
                # crop px -> tile px -> UTM
                coords = [(t["xmin"] + (x0 + pt["x"]) * t["pixel_x"],
                           t["ymax"] - (y0 + pt["y"]) * t["pixel_y"]) for pt in pts]
                geom = Polygon(coords).buffer(0)  # repair self-intersections
                if not geom.is_empty:
                    records.append({"crop": (x0, y0), "geom": geom, "confidence": p["confidence"]})
    return merge_across_seams(records), len(records)


def main() -> None:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("ROBOFLOW_API_KEY")
    model_id = os.getenv("ROBOFLOW_MODEL_ID")
    if not api_key or not model_id:
        sys.exit("Set ROBOFLOW_API_KEY and ROBOFLOW_MODEL_ID in .env (see .env.example).")

    georef = json.loads((TILES_DIR / "tile_georeference.json").read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, t in georef.items():
        tile = Image.open(TILES_DIR / f"{name}.tif").convert("RGB")
        merged, n_raw = detect_tile(tile, t, CACHE_DIR / model_id.replace("/", "__") / name,
                                    api_key, model_id)
        gdf = gpd.GeoDataFrame({"geometry": merged}, crs=t["epsg"])
        gdf.to_file(OUT_DIR / f"{name}.geojson", driver="GeoJSON")
        print(f"{name}: {n_raw} raw outlines -> {len(gdf)} after seam merge")


if __name__ == "__main__":
    main()
