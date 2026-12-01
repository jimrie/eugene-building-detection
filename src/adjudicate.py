"""Recompute metrics after human review of every false positive and miss.

Reads results/metrics.csv (automatic scores) and results/review/labels.csv
(one label per reviewed item) and writes results/adjudicated_metrics.csv.

Adjustments:
  - OSM errors (miss labelled osm_error) leave the reference set.
  - Real structures OSM lacks (fp labelled missing_from_osm or outbuilding)
    join the reference set as correct detections.
Two views are reported:
  - strict:  merged-building cases still count as errors (IoU >= 0.5, one-to-one)
  - relaxed: a building the model found but outlined together with its
    neighbours counts as detected (merged_with_neighbors misses), and an
    outline covering several real buildings is not a false positive
    (merged_buildings false positives)
"""

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    auto = {r["tile"].replace("eugene_", ""): r for r in csv.DictReader(open(RESULTS / "metrics.csv"))}
    labels = list(csv.DictReader(open(RESULTS / "review" / "labels.csv")))
    counts = Counter((r["tile"], r["kind"], r["label"]) for r in labels)

    rows = []
    for tile, a in auto.items():
        c = lambda kind, label: counts[(tile, kind, label)]
        tp, fp, n_ref = int(a["true_pos"]), int(a["false_pos"]), int(a["osm_buildings"])

        added = c("fp", "missing_from_osm") + c("fp", "outbuilding")
        ref = n_ref - c("miss", "osm_error") + added
        tp_strict = tp + added
        fp_strict = fp - added
        merged_found = c("miss", "merged_with_neighbors")
        merged_fp = c("fp", "merged_buildings")

        strict_p = tp_strict / (tp_strict + fp_strict) if tp_strict + fp_strict else 0
        strict_r = tp_strict / ref if ref else 0
        relaxed_p = (tp_strict + merged_fp) / (tp_strict + fp_strict) if tp_strict + fp_strict else 0
        relaxed_r = (tp_strict + merged_found) / ref if ref else 0

        rows.append({
            "tile": tile, "reference_buildings": ref,
            "auto_precision": a["precision"], "auto_recall": a["recall"],
            "strict_precision": round(strict_p, 3), "strict_recall": round(strict_r, 3),
            "relaxed_precision": round(relaxed_p, 3), "relaxed_recall": round(relaxed_r, 3),
            "osm_errors_removed": c("miss", "osm_error"), "structures_added": added,
            "merged_misses": merged_found, "merged_fps": merged_fp,
            "poor_outline": c("fp", "poor_outline") + c("miss", "poor_outline"),
            "clear_misses": c("miss", "model_missed"), "hard_to_see": c("miss", "hard_to_see"),
            "true_non_buildings": c("fp", "not_building"),
        })

    with open(RESULTS / "adjudicated_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['tile']}: auto P {float(r['auto_precision']):.0%} R {float(r['auto_recall']):.0%} | "
              f"strict P {r['strict_precision']:.0%} R {r['strict_recall']:.0%} | "
              f"relaxed P {r['relaxed_precision']:.0%} R {r['relaxed_recall']:.0%}")


if __name__ == "__main__":
    main()
