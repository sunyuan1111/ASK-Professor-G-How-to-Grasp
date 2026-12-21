"""Replace the Git LFS pointer files that the demo needs with their real content.

Usage: python docker/fetch_lfs.py PATH [PATH ...]
Files that are already real (after `git lfs pull`) are left alone.
"""
import hashlib
import sys
from pathlib import Path

import requests

BATCH_URL = (
    "https://github.com/sunyuan1111/ASK-Professor-G-How-to-Grasp.git"
    "/info/lfs/objects/batch"
)
MAGIC = b"version https://git-lfs.github.com/spec/"
MIME = "application/vnd.git-lfs+json"


def read_pointer(path):
    """Return (oid, size) if path is an LFS pointer, else None."""
    data = path.read_bytes()[:400]
    if not data.startswith(MAGIC):
        return None
    fields = dict(line.split(" ", 1) for line in data.decode().splitlines() if " " in line)
    return fields["oid"].split(":", 1)[1], int(fields["size"])


def main():
    pointers = {}
    for root in map(Path, sys.argv[1:]):
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for path in files:
            pointer = read_pointer(path)
            if pointer:
                pointers.setdefault(pointer, []).append(path)
    if not pointers:
        print("[lfs] nothing to fetch")
        return
    body = {
        "operation": "download",
        "transfers": ["basic"],
        "objects": [{"oid": oid, "size": size} for oid, size in pointers],
    }
    reply = requests.post(
        BATCH_URL, json=body, headers={"Accept": MIME, "Content-Type": MIME}, timeout=60
    )
    reply.raise_for_status()
    total = 0
    for item in reply.json()["objects"]:
        action = item["actions"]["download"]
        blob = requests.get(action["href"], headers=action.get("header", {}), timeout=300)
        blob.raise_for_status()
        if hashlib.sha256(blob.content).hexdigest() != item["oid"]:
            raise SystemExit(f"[lfs] checksum mismatch for {item['oid']}")
        for path in pointers[(item["oid"], item["size"])]:
            path.write_bytes(blob.content)
        total += len(blob.content)
    print(f"[lfs] fetched {len(pointers)} objects, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
