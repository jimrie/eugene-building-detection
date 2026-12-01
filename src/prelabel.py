"""Pre-label training crops so a human only has to correct them, not draw from scratch.

For each crop in data/train/:
  - OSM building outlines (hand-mapped, usually accurate) are the base labels,
    merged into one outline per connected block (touching or shared-wall
    sections become one building, matching the Inria training convention).
  - Model outlines are added only where OSM has nothing (overlap with every OSM
    outline is small), which catches garages, sheds and houses OSM is missing.

Writes, per crop, to data/train/upload/:
  <name>.jpg   the image to upload to Roboflow
  <name>.json  COCO-format instance-segmentation annotations ("building")
and colour-coded previews to results/prelabel_previews/.

Model responses are cached in results/cache/train/ (one API call per crop).
"""

import json
import os
import sys
from pathlib import Path

import geopandas as gpd
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from shapely.ops import unary_union

from infer import MIN_CONFIDENCE, predict

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "train"
UPLOAD = TRAIN / "upload"
PREVIEW = ROOT / "results" / "prelabel_previews"
CACHE = ROOT / "results" / "cache" / "train"
NEW_IF_OVERLAP_BELOW = 0.3  # model outline counts as new if <30% of it overlaps OSM
MIN_AREA_M2 = 4.0           # skip specks
WALL_GAP_M = 0.5            # OSM outlines closer than this are one connected block


def to_px(t, x, y):
    return (x - t["xmin"]) / t["pixel_x"], (t["ymax"] - y) / t["pixel_y"]


def rings_px(t, geom):
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    for p in polys:
        if p.geom_type == "Polygon" and p.area >= MIN_AREA_M2:
            yield [to_px(t, x, y) for x, y in p.exterior.coords]


def main() -> None:
    load_dotenv(ROOT / ".env")
    api_key, model_id = os.getenv("ROBOFLOW_API_KEY"), os.getenv("ROBOFLOW_MODEL_ID")
    if not api_key or not model_id:
        sys.exit("Set ROBOFLOW_API_KEY and ROBOFLOW_MODEL_ID in .env (see .env.example).")
    georef = json.loads((TRAIN / "train_georeference.json").read_text())
    UPLOAD.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)

    summary = []
    for name, t in georef.items():
        img = Image.open(TRAIN / f"{name}.tif").convert("RGB")
        osm_file = TRAIN / "osm" / f"{name}.geojson"
        if not osm_file.exists():
            print(f"{name}: no OSM file yet (run fetch_osm.py again), skipped")
            continue
        osm = gpd.read_file(osm_file)
        osm_geoms = [g for g in osm.geometry if g is not None and not g.is_empty]

        result = predict(img, CACHE / model_id.replace("/", "__") / f"{name}.json", api_key, model_id)
        model_new = []
        for p in result.get("predictions", []):
            pts = p.get("points") or []
            if p.get("confidence", 0) < MIN_CONFIDENCE or len(pts) < 3:
                continue
            g = Polygon([(t["xmin"] + q["x"] * t["pixel_x"], t["ymax"] - q["y"] * t["pixel_y"])
                         for q in pts]).buffer(0)
            if g.is_empty or g.area < MIN_AREA_M2:
                continue
            covered = sum(g.intersection(o).area for o in osm_geoms if g.intersects(o))
            if covered / g.area < NEW_IF_OVERLAP_BELOW:
                model_new.append(g)

        # one outline per connected block (labelling convention chosen for v2)
        blocks = []
        if osm_geoms:
            u = unary_union([g.buffer(WALL_GAP_M / 2) for g in osm_geoms]).buffer(-WALL_GAP_M / 2)
            blocks = [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if not g.is_empty]

        # COCO annotations, pixel coordinates
        anns, aid = [], 1
        for source, geoms in (("osm", blocks), ("model", model_new)):
            for g in geoms:
                for ring in rings_px(t, g):
                    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
                    anns.append({"id": aid, "image_id": 1, "category_id": 1, "iscrowd": 0,
                                 "segmentation": [[round(v, 1) for xy in ring for v in xy]],
                                 "bbox": [round(min(xs), 1), round(min(ys), 1),
                                          round(max(xs) - min(xs), 1), round(max(ys) - min(ys), 1)],
                                 "area": round(Polygon(ring).area, 1),
                                 "attributes": {"source": source}})
                    aid += 1
        coco = {"images": [{"id": 1, "file_name": f"{name}.jpg",
                            "width": t["width"], "height": t["height"]}],
                "categories": [{"id": 1, "name": "building", "supercategory": "none"}],
                "annotations": anns}
        img.save(UPLOAD / f"{name}.jpg", quality=95)
        (UPLOAD / f"{name}.json").write_text(json.dumps(coco))

        # preview: white = OSM, orange = model-suggested addition
        prev = img.copy()
        d = ImageDraw.Draw(prev)
        for g in blocks:
            for ring in rings_px(t, g):
                d.line(ring, fill="white", width=2)
        for g in model_new:
            for ring in rings_px(t, g):
                d.line(ring, fill="#e67e22", width=2)
        prev.save(PREVIEW / f"{name}.jpg", quality=85)

        n_osm = sum(1 for a in anns if a["attributes"]["source"] == "osm")
        summary.append((name, n_osm, len(anns) - n_osm))
        print(f"{name}: {n_osm} OSM + {len(anns) - n_osm} model-suggested")

    total_osm = sum(s[1] for s in summary)
    total_model = sum(s[2] for s in summary)
    empty = sum(1 for s in summary if s[1] + s[2] == 0)
    print(f"\n{len(summary)} crops: {total_osm} OSM outlines, {total_model} model suggestions, "
          f"{empty} crops with no buildings")


if __name__ == "__main__":
    main()
