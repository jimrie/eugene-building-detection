"""Score model outlines against OpenStreetMap building footprints.

Matching: one-to-one, greedy by highest IoU, a pair counts at IoU >= IOU_THRESHOLD.

Edge rule (tiles cut buildings off at their borders):
  - Only OSM buildings fully inside the tile count toward recall.
  - A model outline touching the tile border that doesn't match a counted
    building is ignored, not called a false positive.

Writes results/metrics.csv and results/overlay_<tile>.png.

BLOCKS=1 scores against OSM merged into connected blocks (touching or
shared-wall sections become one building, the convention the v2 training
labels use) and writes metrics_blocks.csv / overlay_blocks_<tile>.png instead.
"""

import csv
import json
import os
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from PIL import Image
from shapely.geometry import box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
TILES_DIR = ROOT / "data" / "tiles"
OSM_DIR = ROOT / "data" / "osm"
RESULTS = ROOT / "results" / os.getenv("RUN", "")  # RUN=v2 reads and writes results/v2/
PRED_DIR = RESULTS / "predictions"
IOU_THRESHOLD = 0.5
EDGE_TOLERANCE_M = 1.0  # outlines within 1 m of the border count as touching it
BLOCKS = os.getenv("BLOCKS") == "1"
WALL_GAP_M = 0.5        # same as prelabel.py: OSM outlines closer than this are one block
SUFFIX = "_blocks" if BLOCKS else ""

COLORS = {"match": "#2ecc71", "miss": "#3498db", "fp": "#e67e22", "ignored": "#bbbbbb"}


def iou(a, b) -> float:
    inter = a.intersection(b).area
    return inter / (a.area + b.area - inter) if inter else 0.0


def match(osm: gpd.GeoDataFrame, pred: gpd.GeoDataFrame) -> list[tuple[int, int, float]]:
    candidates = []
    for pi, pg in pred.geometry.items():
        for oi in osm.sindex.query(pg, predicate="intersects"):
            score = iou(pg, osm.geometry.iloc[oi])
            if score >= IOU_THRESHOLD:
                candidates.append((score, pi, osm.index[oi]))
    used_p, used_o, pairs = set(), set(), []
    for score, pi, oi in sorted(candidates, reverse=True):
        if pi not in used_p and oi not in used_o:
            used_p.add(pi)
            used_o.add(oi)
            pairs.append((pi, oi, score))
    return pairs


def to_blocks(osm: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Merge touching OSM outlines; a block is fully inside only if all its parts are."""
    u = unary_union([g.buffer(WALL_GAP_M / 2) for g in osm.geometry]).buffer(-WALL_GAP_M / 2)
    blocks = [g for g in (u.geoms if hasattr(u, "geoms") else [u]) if not g.is_empty]
    cut = osm[~osm["fully_inside"]].geometry
    inside = [not any(b.intersects(c) for c in cut) for b in blocks]
    return gpd.GeoDataFrame({"fully_inside": inside}, geometry=blocks, crs=osm.crs)


def classify(name: str, t: dict):
    """Load OSM and predictions for a tile and label every outline.

    Returns (osm, pred, pairs, matched_o, status_p) where status_p maps each
    prediction index to "match", "fp", or "ignored" (touches the tile edge).
    """
    osm = gpd.read_file(OSM_DIR / f"{name}.geojson")
    if BLOCKS:
        osm = to_blocks(osm)
    osm = osm[osm["fully_inside"]].reset_index(drop=True)
    pred = gpd.read_file(PRED_DIR / f"{name}.geojson").reset_index(drop=True)

    pairs = match(osm, pred)
    matched_p = {p for p, _, _ in pairs}
    matched_o = {o for _, o, _ in pairs}

    border = box(t["xmin"], t["ymin"], t["xmax"], t["ymax"]).exterior.buffer(EDGE_TOLERANCE_M)
    status_p = {}
    for pi, g in pred.geometry.items():
        if pi in matched_p:
            status_p[pi] = "match"
        elif g.intersects(border):
            status_p[pi] = "ignored"
        else:
            status_p[pi] = "fp"
    return osm, pred, pairs, matched_o, status_p


def evaluate_tile(name: str, t: dict) -> dict:
    osm, pred, pairs, matched_o, status_p = classify(name, t)

    tp = len(pairs)
    fp = sum(s == "fp" for s in status_p.values())
    fn = len(osm) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / len(osm) if len(osm) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    mean_iou = sum(s for _, _, s in pairs) / tp if tp else 0.0

    plot_overlay(name, t, osm, pred, matched_o, status_p, recall, precision)
    return {"tile": name, "osm_buildings": len(osm), "predicted": len(pred),
            "true_pos": tp, "false_pos": fp, "missed": fn,
            "ignored_edge": sum(s == "ignored" for s in status_p.values()),
            "precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(f1, 3), "mean_iou_matched": round(mean_iou, 3)}


def plot_overlay(name, t, osm, pred, matched_o, status_p, recall, precision) -> None:
    img = Image.open(TILES_DIR / f"{name}.tif").convert("RGB")
    extent = (t["xmin"], t["xmax"], t["ymin"], t["ymax"])
    fig, ax = plt.subplots(figsize=(10, 10), dpi=130)
    ax.imshow(img, extent=extent)
    for oi, g in osm.geometry.items():
        if oi not in matched_o:
            gpd.GeoSeries([g]).boundary.plot(ax=ax, color=COLORS["miss"], linewidth=1.4)
    for pi, g in pred.geometry.items():
        gpd.GeoSeries([g]).boundary.plot(ax=ax, color=COLORS[status_p[pi]], linewidth=1.4)
    ax.set_title(f"{name.replace('eugene_', '').replace('_', ' ').title()}  |  "
                 f"recall {recall:.0%}  precision {precision:.0%}", fontsize=13)
    handles = [plt.Line2D([], [], color=c, lw=2, label=l) for l, c in [
        ("Matched (IoU ≥ 0.5)", COLORS["match"]), ("Missed OSM building", COLORS["miss"]),
        ("False positive", COLORS["fp"]), ("Edge, not scored", COLORS["ignored"])]]
    ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.85)
    ax.set_axis_off()
    fig.text(0.5, 0.02, "Imagery: OSIP 2024  |  Reference: © OpenStreetMap contributors, ODbL",
             ha="center", fontsize=8)
    fig.savefig(RESULTS / f"overlay{SUFFIX}_{name}.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    georef = json.loads((TILES_DIR / "tile_georeference.json").read_text())
    rows = [evaluate_tile(n, t) for n, t in georef.items()]
    with open(RESULTS / f"metrics{SUFFIX}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['tile']}: recall {r['recall']:.0%} ({r['true_pos']}/{r['osm_buildings']}), "
              f"precision {r['precision']:.0%}, F1 {r['f1']:.2f}, mean IoU {r['mean_iou_matched']}")


if __name__ == "__main__":
    main()
