"""Download OpenStreetMap building footprints for each test tile.

Reads tile extents from data/tiles/tile_georeference.json (UTM 10N, EPSG:26910),
queries the Overpass API for building ways inside each extent, and writes one
GeoJSON per tile to data/osm/, reprojected to the tile CRS and clipped to it.
"""

import argparse
import json
import time
from pathlib import Path

import geopandas as gpd
import requests
from pyproj import Transformer
from shapely.geometry import Polygon, box

ROOT = Path(__file__).resolve().parents[1]
GEOREF = ROOT / "data" / "tiles" / "tile_georeference.json"
OUT_DIR = ROOT / "data" / "osm"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
HEADERS = {"User-Agent": "eugene-building-detection/0.1 (portfolio project)"}


def tile_bbox_wgs84(tile: dict) -> tuple[float, float, float, float]:
    """Return (south, west, north, east) in lat/lon for a tile's UTM extent."""
    to_wgs = Transformer.from_crs(tile["epsg"], 4326, always_xy=True)
    lon_min, lat_min = to_wgs.transform(tile["xmin"], tile["ymin"])
    lon_max, lat_max = to_wgs.transform(tile["xmax"], tile["ymax"])
    return lat_min, lon_min, lat_max, lon_max


def fetch_buildings(bbox: tuple[float, float, float, float]) -> list[Polygon]:
    s, w, n, e = bbox
    query = f"""
    [out:json][timeout:60];
    way["building"]({s},{w},{n},{e});
    out geom;
    """
    resp = None
    for attempt in range(3):
        for url in OVERPASS_URLS:
            try:
                resp = requests.post(url, data={"data": query}, headers=HEADERS, timeout=90)
                if resp.ok:
                    break
            except requests.RequestException:
                resp = None
        if resp is not None and resp.ok:
            break
        time.sleep(5 * (attempt + 1))  # public Overpass servers are often busy
    if resp is None or not resp.ok:
        raise RuntimeError("All Overpass servers failed; try again in a few minutes.")
    records = []
    for el in resp.json()["elements"]:
        coords = [(pt["lon"], pt["lat"]) for pt in el.get("geometry", [])]
        if len(coords) >= 4:
            records.append({"osm_id": f"way/{el['id']}", "geometry": Polygon(coords)})
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Download OSM buildings for a set of tiles.")
    ap.add_argument("--georef", type=Path, default=GEOREF, help="tile georeference JSON")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output folder")
    ap.add_argument("--refresh", action="store_true", help="re-download tiles already fetched")
    a = ap.parse_args()
    tiles = json.loads(a.georef.read_text())
    out_dir = a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, tile in tiles.items():
        if (out_dir / f"{name}.geojson").exists() and not a.refresh:
            continue  # already fetched; resume after an Overpass outage
        records = fetch_buildings(tile_bbox_wgs84(tile))
        if not records:  # fields, river, forest: still a valid (empty) result
            gdf = gpd.GeoDataFrame({"osm_id": [], "fully_inside": []},
                                   geometry=[], crs=tile["epsg"])
            out = out_dir / f"{name}.geojson"
            gdf.to_file(out, driver="GeoJSON")
            print(f"{name}: 0 buildings touch the tile, 0 fully inside -> {out.name}")
            continue
        gdf = gpd.GeoDataFrame(records, crs=4326).to_crs(tile["epsg"])
        extent = box(tile["xmin"], tile["ymin"], tile["xmax"], tile["ymax"])
        whole = gdf[gdf.within(extent)]
        gdf["fully_inside"] = gdf.within(extent)
        gdf["geometry"] = gdf.intersection(extent)
        gdf = gdf[~gdf.is_empty]
        out = out_dir / f"{name}.geojson"
        gdf.to_file(out, driver="GeoJSON")
        print(f"{name}: {len(gdf)} buildings touch the tile, {len(whole)} fully inside -> {out.name}")
        time.sleep(2)  # be polite to the shared Overpass server


if __name__ == "__main__":
    main()
