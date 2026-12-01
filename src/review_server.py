"""Local review UI for false positives and missed buildings.

Run:  .venv/bin/python src/review_server.py   then open http://127.0.0.1:8765

Serves the review page, the item list, and the crop images from
results/review/, and saves every label to results/review/labels.csv as soon as
it's made, so a review session can be stopped and resumed. Python standard
library only; listens on localhost only.
"""

import csv
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "results" / "review"
IMG_DIR = REVIEW / "images"
ITEMS = REVIEW / "items.json"
LABELS = REVIEW / "labels.csv"
PAGE = Path(__file__).resolve().parent / "review_ui" / "index.html"
FIELDS = ["id", "tile", "kind", "ref", "label", "note", "reviewed_at"]
HOST, PORT = "127.0.0.1", 8765


def load_labels() -> dict:
    if not LABELS.exists():
        return {}
    with open(LABELS, newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def save_labels(labels: dict) -> None:
    tmp = LABELS.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(labels.values())
    tmp.replace(LABELS)  # atomic, so a crash never leaves a half-written file


class Handler(BaseHTTPRequestHandler):
    items = {i["id"]: i for i in json.loads(ITEMS.read_text())}
    labels = load_labels()

    def send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/items":
            data = [{**i, "label": self.labels.get(i["id"], {}).get("label", ""),
                     "note": self.labels.get(i["id"], {}).get("note", "")}
                    for i in self.items.values()]
            self.send(200, json.dumps(data).encode(), "application/json")
        elif self.path.startswith("/images/"):
            name = Path(self.path).name  # basename only: no path traversal
            f = IMG_DIR / name
            if f.suffix == ".jpg" and f.is_file():
                self.send(200, f.read_bytes(), "image/jpeg")
            else:
                self.send(404, b"not found", "text/plain")
        else:
            self.send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if self.path != "/label":
            return self.send(404, b"not found", "text/plain")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        item = self.items.get(body.get("id"))
        if item is None:
            return self.send(400, b"unknown item", "text/plain")
        if body.get("label"):
            self.labels[item["id"]] = {
                "id": item["id"], "tile": item["tile"], "kind": item["kind"],
                "ref": item["ref"], "label": body["label"],
                "note": body.get("note", "").strip(),
                "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        else:
            self.labels.pop(item["id"], None)  # cleared
        save_labels(self.labels)
        self.send(200, b'{"ok": true}', "application/json")

    def log_message(self, *args) -> None:
        pass  # keep the terminal quiet


if __name__ == "__main__":
    print(f"Review UI: http://{HOST}:{PORT}   ({len(Handler.labels)} of "
          f"{len(Handler.items)} already labelled)   Ctrl+C to stop")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
