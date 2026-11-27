#!/usr/bin/env python3
"""Fetch only pinned official model files, verifying every Git blob hash."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def fetch(item):
    key, source, entry = item
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe model path: {relative}")
    target = ROOT / "vendor" / key / relative
    if target.exists() and blob_sha(target.read_bytes()) == entry["git_blob_sha1"]:
        return
    url = f"https://raw.githubusercontent.com/{source['repository']}/{source['commit']}/{entry['path']}"
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "r1-o6-scene/0.1"})
            with urllib.request.urlopen(request, timeout=45) as response:
                data = response.read()
            if blob_sha(data) != entry["git_blob_sha1"]:
                raise ValueError(f"Model checksum mismatch: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".part")
            temporary.write_bytes(data)
            temporary.replace(target)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def main():
    sources = json.loads((ROOT / "configs/models.lock.json").read_text())
    items = [(key, source, entry) for key, source in sources.items() for entry in source["files"]]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for count, _ in enumerate(pool.map(fetch, items), 1):
            if count % 10 == 0 or count == len(items):
                print(f"Official model files verified: {count}/{len(items)}", flush=True)
    (ROOT / "vendor/verified_sources.json").write_text(json.dumps(sources, indent=2) + "\n")


if __name__ == "__main__":
    main()
