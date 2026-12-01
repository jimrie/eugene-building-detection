"""Find new (and removed) buildings between two years of Oregon aerial imagery.

  RUN the model:  ROBOFLOW_MODEL_ID=<model> python src/change_detect.py

For each site in SITES:
  1. Download the same 400 m square from OSIP 2018 and OSIP 2024 (same UTM
     box and pixel grid, so the two images line up).
  2. Run the building model on both years (cached per model, like infer.py).
  3. A 2024 outline with little overlap with any 2018 outline is a "new"
     candidate; the reverse is a "gone" candidate. A 2024 outline that
     overlaps a 2018 one but has a very different shape, where the pixels
     changed a lot, is "rebuilt". Long thin outlines (bridges) are skipped.
  4. The model can simply miss a building in one year, which would look like
     a change. So each candidate also needs the pixels themselves to have
     changed: the mean colour difference inside the outline, after
     normalising each image, must pass PIXEL_CHANGE_MIN.

Writes images and docs/changes/data.json for the before/after page in
docs/changes/index.html.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from pyproj import Transformer

from fetch_imagery import EPSG, export
from infer import CACHE_DIR, detect_tile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "changes"
OUT = ROOT / "docs" / "changes"
YEARS = (2018, 2024)
HALF_M, PX = 200.0, 1312  # same scale as the test tiles (~0.305 m/px)

# (lat, lon, title, what's there)
SITES = {
    "uo_campus": (44.0440, -123.0700, "University of Oregon",
                  "Hayward Field rebuild, Knight Campus and Unthank Hall"),
    "east_mountain": (44.0290, -123.0437, "East Mountain",
                      "New Holt Homes subdivision off Deerfern Rd in the south hills"),
    "nelson_place": (44.0687, -123.1899, "Nelson Place",
                     "DevNW affordable townhouses on St. Charles St, across from Prairie Mountain School"),
    "downtown_riverfront": (44.0540, -123.0841, "Downtown riverfront",
                            "Redevelopment of the old EWEB riverfront site"),
}

MIN_AREA_M2 = 30.0        # ignore sheds and specks
OVERLAP_MAX = 0.25        # "new" if under 25% of it overlaps last year's outlines
PIXEL_CHANGE_MIN = float(os.getenv("PIXEL_CHANGE_MIN", "0.5"))
MAX_ELONGATION = 6.0      # long thin "buildings" are bridges and road decks
REBUILT_IOU_MAX = 0.3     # overlaps last year's outline but a very different shape...
REBUILT_CHANGE_MIN = 1.0  # ...and the pixels changed a lot: torn down and rebuilt

to_utm = Transformer.from_crs(4326, EPSG, always_xy=True)


def normalised(img: Image.Image) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32)
    return (a - a.mean(axis=(0, 1))) / (a.std(axis=(0, 1)) + 1e-6)


def to_px(t, x, y):
    return (x - t["xmin"]) / t["pixel_x"], (t["ymax"] - y) / t["pixel_y"]


def ring_px(t, g):
    return [to_px(t, x, y) for x, y in g.exterior.coords]


def pixel_change(t, g, a, b) -> float:
    mask = Image.new("L", (t["width"], t["height"]), 0)
    ImageDraw.Draw(mask).polygon(ring_px(t, g), fill=1)
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return 0.0
    return float(np.abs(a[m] - b[m]).mean())


def elongation(g) -> float:
    r = g.minimum_rotated_rectangle
    xs = list(r.exterior.coords)
    sides = sorted(((xs[i][0] - xs[i + 1][0]) ** 2 + (xs[i][1] - xs[i + 1][1]) ** 2) ** 0.5
                   for i in range(2))
    return sides[1] / max(sides[0], 1e-6)


def candidates(now, before, t, a_now, a_before, kind):
    """Yield (geometry, kind, pixel change) for outlines that changed."""
    for g in now:
        if g.geom_type != "Polygon" or g.area < MIN_AREA_M2 or elongation(g) > MAX_ELONGATION:
            continue
        touching = [o for o in before if g.intersects(o)]
        covered = sum(g.intersection(o).area for o in touching)
        if covered / g.area < OVERLAP_MAX:
            score = pixel_change(t, g, a_now, a_before)
            yield g, kind if score >= PIXEL_CHANGE_MIN else f"{kind}_unconfirmed", score
        elif kind == "new":
            best = max(g.intersection(o).area / g.union(o).area for o in touching)
            score = pixel_change(t, g, a_now, a_before)
            if best < REBUILT_IOU_MAX and score >= REBUILT_CHANGE_MIN:
                yield g, "rebuilt", score


def main() -> None:
    load_dotenv(ROOT / ".env")
    api_key, model_id = os.getenv("ROBOFLOW_API_KEY"), os.getenv("ROBOFLOW_MODEL_ID")
    if not api_key or not model_id:
        sys.exit("Set ROBOFLOW_API_KEY and ROBOFLOW_MODEL_ID (see .env.example).")
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    sites = []
    for name, (lat, lon, title, blurb) in SITES.items():
        x, y = to_utm.transform(lon, lat)
        box = (x - HALF_M, y - HALF_M, x + HALF_M, y + HALF_M)
        imgs, outlines, t = {}, {}, None
        for year in YEARS:
            tif = RAW / f"{name}_{year}.tif"
            meta = RAW / f"{name}_{year}.json"
            if not tif.exists():
                meta.write_text(json.dumps(export(*box, PX, tif, year=year)))
            t = json.loads(meta.read_text())
            imgs[year] = Image.open(tif).convert("RGB")
            imgs[year].save(OUT / f"{name}_{year}.jpg", quality=82)
            cache = CACHE_DIR / model_id.replace("/", "__") / "changes" / f"{name}_{year}"
            outlines[year], _ = detect_tile(imgs[year], t, cache, api_key, model_id)

        a_old, a_new = normalised(imgs[YEARS[0]]), normalised(imgs[YEARS[1]])
        found = []
        for kind, now, before, an, ab in (
                ("new", outlines[YEARS[1]], outlines[YEARS[0]], a_new, a_old),
                ("gone", outlines[YEARS[0]], outlines[YEARS[1]], a_old, a_new)):
            for g, k, score in candidates(now, before, t, an, ab, kind):
                found.append({"kind": k,
                              "area_m2": round(g.area), "pixel_change": round(score, 2),
                              "px": [[round(px, 1), round(py, 1)] for px, py in ring_px(t, g)]})
        counts = {k: sum(f["kind"] == k for f in found) for k in ("new", "gone", "rebuilt")}
        print(f"{name}: {len(outlines[YEARS[0]])} buildings in {YEARS[0]}, "
              f"{len(outlines[YEARS[1]])} in {YEARS[1]}; {counts['new']} new, {counts['rebuilt']} rebuilt, {counts['gone']} gone, "
              f"{sum('unconfirmed' in f['kind'] for f in found)} rejected by the pixel check")
        sites.append({"id": name, "title": title, "blurb": blurb, "size": PX,
                      "center": [lat, lon], "years": list(YEARS), "changes": found,
                      "outlines": {str(yr): [ring_px(t, g) for g in outlines[yr]
                                             if g.geom_type == "Polygon" and g.area >= MIN_AREA_M2]
                                   for yr in YEARS}})

    for s in sites:  # round outline coordinates to keep the file small
        s["outlines"] = {yr: [[[round(px), round(py)] for px, py in r] for r in rings]
                         for yr, rings in s["outlines"].items()}
    (OUT / "data.json").write_text(json.dumps({"model": model_id.split("/")[-1], "sites": sites}))
    print(f"wrote {OUT / 'data.json'}")


if __name__ == "__main__":
    main()
