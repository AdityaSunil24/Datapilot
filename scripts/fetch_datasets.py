"""Download real public datasets through legitimate access and record provenance.

Usage:
  python scripts/fetch_datasets.py penguins          # Palmer Penguins (CC0)
  python scripts/fetch_datasets.py dabench           # InfiAgent-DABench dev questions/labels/tables (CC BY-NC 4.0)
  python scripts/fetch_datasets.py googleplay        # Kaggle: needs your own Kaggle credentials (KAGGLE_USERNAME/KAGGLE_KEY)
  python scripts/fetch_datasets.py all               # penguins + dabench (+ googleplay if credentials are present)

Writes files under data/real/<name>/ and appends to data/real/provenance.json. Hashes, sizes and
retrieval times come from the actual download; nothing is hard-coded or pre-filled.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"
PROV = REAL / "provenance.json"

PENGUINS_URL = "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"
PENGUINS_LICENSE_URL = "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/LICENSE.md"
DAB_BASE = "https://raw.githubusercontent.com/InfiAgent/InfiAgent/main/examples/DA-Agent/data"
KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/lava18/google-play-store-apps"


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _get(url: str, **kw) -> requests.Response:
    r = requests.get(url, timeout=120, **kw)
    r.raise_for_status()
    return r


def _load_prov() -> dict:
    return json.loads(PROV.read_text()) if PROV.exists() else {"entries": {}}


def _save_prov(p: dict) -> None:
    REAL.mkdir(parents=True, exist_ok=True)
    PROV.write_text(json.dumps(p, indent=2, sort_keys=True))


def fetch_penguins() -> None:
    out = REAL / "penguins"
    out.mkdir(parents=True, exist_ok=True)
    r = _get(PENGUINS_URL)
    (out / "penguins.csv").write_bytes(r.content)
    lic = _get(PENGUINS_LICENSE_URL).content
    (out / "LICENSE.md").write_bytes(lic)
    n_rows = r.content.count(b"\n") - 1
    p = _load_prov()
    p["entries"]["penguins"] = {
        "name": "Palmer Penguins (Adelie, Chinstrap, Gentoo; Palmer Station LTER)",
        "file": "penguins/penguins.csv", "source_url": PENGUINS_URL,
        "licence": "CC0 1.0 (verified from LICENSE.md in the source repository; README states data released under CC0 per Palmer Station LTER data policy)",
        "licence_file": "penguins/LICENSE.md", "licence_sha256": _sha(lic),
        "citation": "Horst AM, Hill AP, Gorman KB (2020). palmerpenguins R package, doi:10.5281/zenodo.3960218",
        "retrieved_at": _now(), "sha256": _sha(r.content), "bytes": len(r.content), "data_rows_by_newline_count": n_rows,
    }
    _save_prov(p)
    print(f"penguins: {len(r.content)} bytes sha256={_sha(r.content)[:16]}...")


def fetch_dabench() -> None:
    out = REAL / "dabench"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    qraw = _get(f"{DAB_BASE}/da-dev-questions.jsonl").content
    lraw = _get(f"{DAB_BASE}/da-dev-labels.jsonl").content
    (out / "da-dev-questions.jsonl").write_bytes(qraw)
    (out / "da-dev-labels.jsonl").write_bytes(lraw)
    questions = [json.loads(x) for x in qraw.decode().splitlines() if x.strip()]
    files = sorted({q["file_name"] for q in questions})
    tables = {}
    for fn in files:
        c = _get(f"{DAB_BASE}/da-dev-tables/{fn}").content
        (out / "tables" / fn).write_bytes(c)
        tables[fn] = {"sha256": _sha(c), "bytes": len(c)}
    p = _load_prov()
    p["entries"]["dabench"] = {
        "name": "InfiAgent-DABench (DAEval) public dev split",
        "source_url": f"{DAB_BASE}/", "paper": "Hu et al., ICML 2024, https://proceedings.mlr.press/v235/hu24s.html",
        "licence": "Data licence CC BY-NC 4.0 as stated by the repository README badge (non-commercial, attribution required); verify before any other use",
        "retrieved_at": _now(), "questions_sha256": _sha(qraw), "labels_sha256": _sha(lraw),
        "n_questions": len(questions), "n_tables": len(files), "tables": tables,
    }
    _save_prov(p)
    print(f"dabench: {len(questions)} questions, {len(files)} tables")


def fetch_googleplay() -> int:
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if not (user and key):
        cfg = Path.home() / ".kaggle" / "kaggle.json"
        if cfg.exists():
            j = json.loads(cfg.read_text())
            user, key = j.get("username"), j.get("key")
    if not (user and key):
        print("BLOCKED: Kaggle credentials not found (set KAGGLE_USERNAME/KAGGLE_KEY or ~/.kaggle/kaggle.json). "
              "Accept the dataset terms on https://www.kaggle.com/datasets/lava18/google-play-store-apps first.",
              file=sys.stderr)
        return 2
    try:
        r = requests.get(KAGGLE_URL, auth=(user, key), timeout=300)
        r.raise_for_status()
    except requests.RequestException as e:
        print(f"BLOCKED: Kaggle download failed: {e}", file=sys.stderr)
        return 3
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
        bad = z.testzip()
        if bad:
            print(f"BLOCKED: corrupt zip member {bad}", file=sys.stderr)
            return 4
    except zipfile.BadZipFile:
        print("BLOCKED: response was not a zip archive", file=sys.stderr)
        return 4
    out = REAL / "googleplay"
    out.mkdir(parents=True, exist_ok=True)
    members = {}
    for m in z.namelist():
        name = Path(m).name
        if not name.lower().endswith(".csv"):
            continue
        data = z.read(m)
        (out / name).write_bytes(data)
        members[name] = {"sha256": _sha(data), "bytes": len(data)}
    p = _load_prov()
    p["entries"]["googleplay"] = {
        "name": "Google Play Store Apps (Kaggle, lava18)", "source_url": "https://www.kaggle.com/datasets/lava18/google-play-store-apps",
        "licence": "NOT VERIFIED by this script - read the licence/terms on the Kaggle dataset page before use",
        "retrieved_at": _now(), "archive_sha256": _sha(r.content), "files": members,
    }
    _save_prov(p)
    print(f"googleplay: {list(members)}")
    return 0


def main(argv: list[str]) -> int:
    what = argv[1] if len(argv) > 1 else "all"
    rc = 0
    if what in ("penguins", "all"):
        fetch_penguins()
    if what in ("dabench", "all"):
        fetch_dabench()
    if what == "googleplay":
        rc = fetch_googleplay()
    elif what == "all" and (os.environ.get("KAGGLE_KEY") or (Path.home() / ".kaggle" / "kaggle.json").exists()):
        rc = fetch_googleplay()
    if what not in ("penguins", "dabench", "googleplay", "all"):
        print(__doc__)
        return 1
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
