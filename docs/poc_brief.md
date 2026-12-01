# POC brief: building footprints from aerial imagery

*Hypothetical customer scenario, written the way I'd scope a proof of concept before building anything.*

## Customer
A mid-sized city's planning department (hypothetical). Their building footprint layer is out of date, and they want to know whether a computer vision model can flag buildings from the 2024 statewide aerial imagery, so staff spend their time reviewing changes instead of digitizing by hand.

## Question the POC answers
Can an off-the-shelf segmentation model, trained on a public dataset, find buildings in local imagery well enough to be worth a full pilot?

## Scope
- **Imagery:** Oregon Statewide Imagery Program (OSIP) 2024, about 0.3 m per pixel
- **Test areas:** three 400 m × 400 m tiles in Eugene, OR, picked to cover different building types
  - Friendly residential: dense single-family homes
  - West University: apartments and mixed-use
  - West 11th: large commercial and warehouse buildings
- **Model:** building segmentation model trained in Roboflow on 500 images from the Inria Aerial Image Labeling dataset
- **Reference data:** OpenStreetMap building footprints (© OpenStreetMap contributors, ODbL)

## Out of scope
- Production deployment, change detection between years, and a full citywide run
- Fixing OSM's own errors (OSM is the reference here, not ground truth)

## Success criteria
| Metric | Target to recommend a pilot |
|---|---|
| Building-level recall (OSM buildings found, IoU ≥ 0.5) | ≥ 80% on residential |
| Building-level precision (model outlines that match a building) | ≥ 80% |
| Consistency across building types | No tile type falls below 60% recall |

## Evaluation method
1. Run the model on each tile in 512 px crops with 64 px overlap (close to the training image scale) and stitch the crop outlines back into tile coordinates.
2. Match model outlines to OSM footprints one-to-one at IoU ≥ 0.5.
3. Report precision, recall, and F1 per tile, and review misses and false positives by eye.
4. Edge rule: only OSM buildings fully inside a tile are scored. Model outlines touching the tile edge that don't match one are ignored rather than counted as false positives.

## Deliverables
- Reproducible pipeline (this repo)
- Per-tile metrics and visual error review
- Recommendation: go, no-go, or what to fix first
