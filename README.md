# Building detection on Eugene, OR aerial imagery: a proof of concept

Can an off-the-shelf building segmentation model find buildings in local aerial imagery well enough to justify a pilot? I scoped this as a proof of concept for a hypothetical city planning department, ran a model trained in Roboflow over three neighborhoods in Eugene, and checked every result against OpenStreetMap. Then I reviewed every disagreement by hand.

Not yet, though the model is closer than the raw scores suggest. On the apartment tile, most of what the scores counted as misses were buildings the model found and outlined differently from OSM. The gaps that remain are outline accuracy and houses under tree cover, which is what a retraining round should target.

I then retrained with 20 hand-corrected crops of Eugene imagery added (v2). Recall went up on all three test tiles, and precision rose or stayed about the same. It still falls short of the brief's targets, and outline accuracy barely changed.

![Residential tile: model outlines vs OpenStreetMap](results/overlay_eugene_friendly_residential.png)

## Results (v1)

Three 400 m × 400 m tiles from the Oregon Statewide Imagery Program 2024 (about 0.3 m per pixel). A model outline counts as a match when it overlaps an OSM building at IoU ≥ 0.5, one-to-one.

| Tile | Automatic (P / R) | After my review, strict | Counting merged buildings as found |
|---|---|---|---|
| Friendly residential (163 OSM buildings) | 76% / 72% | 84% / 75% | 87% / 82% |
| West University apartments (70) | 76% / 36% | 79% / 38% | 97% / 87% |
| West 11th commercial (9) | 71% / 56% | 71% / 83% | 71% / 83% |

*P = precision, R = recall. Full numbers: [`results/metrics.csv`](results/metrics.csv), [`results/adjudicated_metrics.csv`](results/adjudicated_metrics.csv).*

Against the success criteria in the [POC brief](docs/poc_brief.md) (80% recall on residential, 80% precision, no tile type under 60% recall), the automatic scores are a no-go. After review, residential precision clears 80% and recall sits at 75%, just short.

## What the review found

Automatic scores against OSM only tell you where the two disagree, not who's right. So I built a small review tool and labelled all 142 disagreements (47 model outlines with no OSM match, 95 OSM buildings the model didn't match), one at a time.

| What I found | Count | Whose problem |
|---|---|---|
| Model outlined a connected block as one building; OSM splits it into several | 47 misses + 10 outlines | Definition: needs a customer decision |
| Outline in the right place but too far off to reach IoU 0.5 | 37 | Model |
| Clearly visible building the model missed | 14 | Model |
| Real structure OSM doesn't have (houses, garages, sheds) | 14 | Reference data |
| Building hidden by trees or shadow | 11 | Model, partly imagery |
| OSM entry that isn't a building (bus stop shelter, open-sided cover) | 7 | Reference data |
| Model outline on something that isn't a building | 2 | Model |

The first row matters most. On the apartment tile, 34 of 45 "misses" were buildings the model found but drew as one outline with their neighbors, where OSM maps each section separately. Whether that counts as wrong depends on what the customer needs: one footprint per connected structure, or one per address. Retraining won't settle that. In a real engagement I'd agree it with the customer before running the evaluation.

![Review tool](docs/images/review_tool.png)

## How I got here: the stitching bug

The first run, inside the Roboflow Agent, matched 17 of 182 buildings on the residential tile, even though the training summary said 84% precision and 84% recall. Plenty of the missed houses were obvious.

My guess was scale. The tile is 1,312 px and the model takes 384 px input, so every house was being shrunk until it was too small to detect. I had the agent re-run the tile in smaller crops, and the match count went *down*:

![384 px slices: the stitched result is mostly duplicates](docs/images/sliced_test_friendly_residential.jpg)

That didn't fit, so I looked at the raw masks for each crop before they were stitched back together. The model had outlined almost every house. The stitching step was placing them in the wrong spots, on yards and pavement:

![Raw crop masks (bottom) vs the broken stitched result (top right)](docs/images/scale_test_friendly_residential.jpg)

With the stitching fixed and 512 px crops (close to the model's training scale), the agent's run matched 150 of 182. So scale really was the problem, and the bug had hidden it.

This repo's pipeline is my rebuild of that process as code I control: overlapping crops, an explicit seam merge, and a stricter scoring rule (IoU ≥ 0.5, one-to-one, buildings fully inside the tile). That's why its numbers differ from the agent's.

## v2: retrained with local imagery

I fetched 30 random 512 px crops of the same 2024 imagery, each at least 500 m from the test tiles. The 20 that contain buildings were pre-labelled automatically: OSM outlines merged into one outline per connected block, plus v1 model outlines where OSM had nothing. I corrected them by hand in Roboflow, added them to the 500 Inria images, and trained the same model type (RF-DETR Seg Small). Scripts: `src/prelabel.py`, `src/roboflow_upload.py`.

Same three test tiles, same scoring. "Connected blocks" scores against OSM with touching buildings merged, the definition the v2 labels use.

| Tile | v1 vs OSM | v2 vs OSM | v1 vs connected blocks | v2 vs connected blocks |
|---|---|---|---|---|
| Friendly residential (163) | 76% / 72% | 75% / 78% | 76% / 72% | 75% / 78% |
| West University apartments (70 OSM, 47 blocks) | 76% / 36% | 89% / 46% | 82% / 57% | 94% / 70% |
| West 11th commercial (9) | 71% / 56% | 75% / 67% | 71% / 56% | 75% / 67% |

*P / R. No residential buildings touch, so both definitions give the same numbers there. Files: [`results/v2/`](results/v2/), [`results/metrics_blocks.csv`](results/metrics_blocks.csv).*

- Residential: 128 of 163 buildings found, up from 117. Precision was about the same (76% before, 75% now).
- Apartments: precision rose from 76% to 89%. Under the connected-block definition, recall went from 57% to 70%, clearing the brief's 60% floor for every tile type.
- Outline accuracy didn't move: mean IoU of matched residential buildings went from 0.65 to 0.66. That's the main thing keeping residential precision under 80%.

These are automatic scores. My hand review covered v1's outlines, so v2 hasn't had one yet. The commercial tile has only 9 buildings, so one building there moves recall by 11 points.

![v2 on the apartment tile, scored against connected blocks](results/v2/overlay_blocks_eugene_west_university_apartments.png)

## Spin-off: what got built, 2018 to 2024

The same v2 model, run on 2018 and 2024 imagery of four Eugene spots, flags new, rebuilt and demolished buildings. **[Open the before/after page](https://jimrie.github.io/eugene-building-detection/changes/)** and drag the slider. It finds the new East Mountain subdivision house by house, and it also misses a big new apartment building on the riverfront. Code: [`src/change_detect.py`](src/change_detect.py).

## Recommendation

1. Agree on the building definition with the customer first. If one footprint per connected structure is acceptable, the apartment tile goes from 38% to 87% recall without touching the model.
2. Keep adding local training data, aimed at outline accuracy and tree-covered houses (62 of v1's remaining errors). Twenty local crops raised recall on every tile but didn't improve outlines, so the next batch should include more crops with trees and irregular roofs. Training data must stay outside the three test tiles so the comparison stays fair.
3. Treat OSM as a reference, not ground truth. It had 21 errors or gaps across three small tiles. A pilot needs a reviewed reference set.

The same approach works for other customers. [Here's a pilot proposal](docs/pilot_proposal.md) for a gas pipeline operator, which needs a yearly count of occupied buildings along its pipelines.

## Pipeline

```
src/fetch_imagery.py   download OSIP 2024 imagery (test tiles, or training crops away from them)
src/fetch_osm.py       download OSM building footprints for each tile (Overpass API)
src/infer.py           run the Roboflow model on 512 px crops with 64 px overlap, stitch, merge seams
src/evaluate.py        match to OSM at IoU >= 0.5, write metrics and overlay images
src/export_review.py   cut a close-up for every false positive and miss
src/review_server.py   local review UI (Python standard library), saves labels to CSV
src/adjudicate.py      recompute metrics from the review labels
src/prelabel.py        pre-label training crops from OSM (connected blocks) plus model suggestions
src/roboflow_upload.py upload pre-labelled crops and their annotations to a Roboflow project
```

### Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env            # add your Roboflow API key and model ID
.venv/bin/python src/fetch_imagery.py test
.venv/bin/python src/fetch_osm.py
.venv/bin/python src/infer.py
.venv/bin/python src/evaluate.py
.venv/bin/python src/export_review.py
.venv/bin/python src/review_server.py   # then open http://127.0.0.1:8765
.venv/bin/python src/adjudicate.py
```

To score a second model without overwriting the first, set `RUN` (outputs go to `results/<RUN>/`). `BLOCKS=1` scores against connected blocks:

```bash
.venv/bin/python src/fetch_imagery.py train --n 30
.venv/bin/python src/fetch_osm.py --georef data/train/train_georeference.json --out data/train/osm
.venv/bin/python src/prelabel.py
.venv/bin/python src/roboflow_upload.py --project <project-slug>
# after training in Roboflow:
RUN=v2 ROBOFLOW_MODEL_ID=<new-model-id> .venv/bin/python src/infer.py
RUN=v2 .venv/bin/python src/evaluate.py
RUN=v2 BLOCKS=1 .venv/bin/python src/evaluate.py
```

`infer.py` caches every API response, so re-runs are free once the first pass is done.

## Details

- **Model:** RF-DETR Seg (Small). v1 trained with the Roboflow Agent on 500 images from the [Inria Aerial Image Labeling dataset](https://project.inria.fr/aerialimagelabeling/); v2 on those plus 20 corrected Eugene crops
- **Imagery:** Oregon Statewide Imagery Program (OSIP) 2024, via the [Oregon Explorer image service](https://imagery.oregonexplorer.info/arcgis/rest/services/OSIP_2024)
- **Reference:** © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL
- **Edge rule:** only OSM buildings fully inside a tile are scored; model outlines touching the tile edge that don't match are ignored, not counted as false positives
- **Seam merge:** outlines from neighboring crops are merged when their overlap covers more than 20% of the smaller one. Without it, residential precision falls from 76% to 52% because of double-counted buildings.

## About

Built by Josie Imrie. I'm a technical project manager and former senior QA engineer with a geospatial background, including reviewing ML-generated building outlines at Enview. I wrote the brief, made the evaluation decisions, and reviewed every result myself. I directed Claude Code to write the pipeline code and the review tool.
