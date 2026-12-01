"""Download Oregon Statewide Imagery Program (OSIP) 2024 aerial imagery.

  python src/fetch_imagery.py test              # re-download the 3 test tiles
  python src/fetch_imagery.py train --n 30      # new 512 px crops for training

Test tiles: 400 m squares around fixed points, 1312 x 1312 px (~0.305 m/px),
UTM zone 10N (EPSG:26910). Saved to data/tiles/.

Training crops: random 512 x 512 px squares at the same pixel size, inside an
Eugene bounding box, kept at least EXCLUSION_M away from every test tile so
the test set stays unseen. Saved to data/train/ with a georeference JSON.

Source: OSIP 2024, Oregon Explorer image service (public).
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import requests
from pyproj import Transformer
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ("https://imagery.oregonexplorer.info/arcgis/rest/services/"
           "OSIP_{year}/OSIP_{year}_WM/ImageServer/exportImage")
EPSG = 26910
TEST_TILES = {
    "eugene_west_university_apartments": (44.0447, -123.0793),
    "eugene_friendly_residential": (44.0335, -123.1060),
    "eugene_west_11th_commercial": (44.0498, -123.1450),
}
TEST_HALF_M, TEST_PX = 200.0, 1312
TRAIN_PX = 512
TRAIN_HALF_M = TRAIN_PX * (2 * TEST_HALF_M / TEST_PX) / 2  # same m/px as test tiles
EUGENE_BBOX = (-123.20, 44.00, -123.03, 44.10)  # lon_min, lat_min, lon_max, lat_max
EXCLUSION_M = 500
HEADERS = {"User-Agent": "eugene-building-detection/0.1 (portfolio project)"}

to_utm = Transformer.from_crs(4326, EPSG, always_xy=True)


def export(xmin, ymin, xmax, ymax, px, out: Path, bbox_sr: int = EPSG, year: int = 2024) -> dict:
    """Request one image (output in UTM) and save it as GeoTIFF."""
    q = {"bbox": f"{xmin},{ymin},{xmax},{ymax}", "bboxSR": bbox_sr, "imageSR": EPSG,
         "size": f"{px},{px}", "format": "tiff", "pixelType": "U8", "f": "json"}
    r = requests.get(SERVICE.format(year=year), params=q, headers=HEADERS, timeout=90)
    r.raise_for_status()
    meta = r.json()
    if "href" not in meta:
        raise RuntimeError(f"Image service error: {meta}")
    img = requests.get(meta["href"], headers=HEADERS, timeout=90)
    img.raise_for_status()
    out.write_bytes(img.content)
    ext = meta["extent"]
    return {"width": px, "height": px, "epsg": EPSG,
            "xmin": ext["xmin"], "ymax": ext["ymax"], "xmax": ext["xmax"], "ymin": ext["ymin"],
            "pixel_x": (ext["xmax"] - ext["xmin"]) / px, "pixel_y": (ext["ymax"] - ext["ymin"]) / px}


def square(lat, lon, half):
    x, y = to_utm.transform(lon, lat)
    return x - half, y - half, x + half, y + half


def fetch_test(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    georef = {}
    for name, (lat, lon) in TEST_TILES.items():
        # The original tiles were requested with a lat/lon box (approximate
        # metres-to-degrees); kept as-is so re-downloads match them exactly.
        dlat = TEST_HALF_M / 111320
        dlon = TEST_HALF_M / (111320 * math.cos(math.radians(lat)))
        georef[name] = export(lon - dlon, lat - dlat, lon + dlon, lat + dlat,
                              TEST_PX, out_dir / f"{name}.tif", bbox_sr=4326)
        print(f"{name}: saved")
    (out_dir / "tile_georeference.json").write_text(json.dumps(georef, indent=1))


def fetch_train(n: int, seed: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_out = [box(*square(lat, lon, TEST_HALF_M)).buffer(EXCLUSION_M)
                for lat, lon in TEST_TILES.values()]
    rng = random.Random(seed)
    georef, taken = {}, []
    while len(georef) < n:
        lon = rng.uniform(EUGENE_BBOX[0], EUGENE_BBOX[2])
        lat = rng.uniform(EUGENE_BBOX[1], EUGENE_BBOX[3])
        footprint = box(*square(lat, lon, TRAIN_HALF_M))
        if any(footprint.intersects(k) for k in keep_out) or any(footprint.intersects(t) for t in taken):
            continue
        name = f"train_{len(georef):03d}"
        georef[name] = export(*footprint.bounds, TRAIN_PX, out_dir / f"{name}.tif")
        georef[name]["center_latlon"] = [round(lat, 5), round(lon, 5)]
        taken.append(footprint)
        print(f"{name}: saved ({lat:.4f}, {lon:.4f})")
        time.sleep(0.5)
    (out_dir / "train_georeference.json").write_text(json.dumps(georef, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["test", "train"])
    ap.add_argument("--n", type=int, default=30, help="number of training crops")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, help="output folder (default data/tiles or data/train)")
    a = ap.parse_args()
    if a.mode == "test":
        fetch_test(a.out or ROOT / "data" / "tiles")
    else:
        fetch_train(a.n, a.seed, a.out or ROOT / "data" / "train")


if __name__ == "__main__":
    main()
