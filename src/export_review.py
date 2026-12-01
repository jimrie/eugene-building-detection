"""Export every false positive and missed building as a review item.

For each item, saves two close-up images (plain imagery, and imagery with
outlines drawn) to results/review/images/, and writes results/review/items.json
for the review UI (src/review_server.py).

Overlay colours:
  thick orange  = the model outline being reviewed (false positive)
  thick blue    = the OSM building being reviewed (missed)
  thin white    = other OSM buildings nearby
  thin green    = other model outlines nearby
"""

import json
from pathlib import Path

from PIL import Image, ImageDraw

from evaluate import TILES_DIR, classify

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review"
IMG_DIR = OUT / "images"

PAD_M = 12        # metres of context around the item
MIN_SPAN_M = 40   # small sheds still get a readable neighbourhood
DISPLAY_PX = 480  # crops are upscaled to this size for the UI


def to_px(t, x, y):
    return (x - t["xmin"]) / t["pixel_x"], (t["ymax"] - y) / t["pixel_y"]


def rings(geom):
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    for p in polys:
        yield p.exterior.coords


def export_item(tile_img, t, focus, focus_color, osm, pred, item_id):
    minx, miny, maxx, maxy = focus.bounds
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    half = max(maxx - minx, maxy - miny, MIN_SPAN_M) / 2 + PAD_M
    x0, y0 = to_px(t, cx - half, cy + half)
    x1, y1 = to_px(t, cx + half, cy - half)
    box_px = tuple(int(round(v)) for v in (x0, y0, x1, y1))
    crop = tile_img.crop(box_px)  # PIL pads with black past the tile edge
    scale = DISPLAY_PX / crop.width
    plain = crop.resize((DISPLAY_PX, DISPLAY_PX), Image.LANCZOS)

    annotated = plain.copy()
    draw = ImageDraw.Draw(annotated)
    window = focus.buffer(half * 1.5)

    def draw_geom(geom, color, width):
        for ring in rings(geom):
            pts = []
            for x, y in ring:
                px, py = to_px(t, x, y)
                pts.append(((px - box_px[0]) * scale, (py - box_px[1]) * scale))
            draw.line(pts, fill=color, width=width)

    for g in osm.geometry:
        if g.intersects(window) and not g.equals(focus):
            draw_geom(g, "white", 2)
    for g in pred.geometry:
        if g.intersects(window) and not g.equals(focus):
            draw_geom(g, "#2ecc71", 2)
    draw_geom(focus, focus_color, 4)

    plain.save(IMG_DIR / f"{item_id}_plain.jpg", quality=90)
    annotated.save(IMG_DIR / f"{item_id}_overlay.jpg", quality=90)


def main() -> None:
    georef = json.loads((TILES_DIR / "tile_georeference.json").read_text())
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for name, t in georef.items():
        osm, pred, pairs, matched_o, status_p = classify(name, t)
        tile_img = Image.open(TILES_DIR / f"{name}.tif").convert("RGB")
        short = name.replace("eugene_", "")

        for pi, status in status_p.items():
            if status != "fp":
                continue
            item_id = f"{short}__fp_{pi}"
            g = pred.geometry[pi]
            export_item(tile_img, t, g, "#e67e22", osm, pred, item_id)
            items.append({"id": item_id, "tile": short, "kind": "fp",
                          "ref": f"prediction {pi}", "area_m2": round(g.area, 1)})

        for oi in osm.index:
            if oi in matched_o:
                continue
            osm_id = osm.at[oi, "osm_id"]
            item_id = f"{short}__miss_{osm_id.replace('/', '_')}"
            g = osm.geometry[oi]
            export_item(tile_img, t, g, "#3498db", osm, pred, item_id)
            items.append({"id": item_id, "tile": short, "kind": "miss",
                          "ref": osm_id, "area_m2": round(g.area, 1)})

    (OUT / "items.json").write_text(json.dumps(items, indent=1))
    n_fp = sum(i["kind"] == "fp" for i in items)
    print(f"Exported {len(items)} review items ({n_fp} false positives, "
          f"{len(items) - n_fp} misses) -> {OUT}")


if __name__ == "__main__":
    main()
