"""Fetch the immutable files used by the existing ProteinGym #121 submission at build time."""

import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import snapshot_download

REVISION = "bce58e4cc8806a8ed160ab9bb754a4d61260d2ac"
BASE = f"https://raw.githubusercontent.com/tyang816/ProteinGym/{REVISION}/proteingym/baselines"
REVISIONS = {
    20: "de507eaa04ff7a01c5ee1faa6b3fe61b5b82a4f5",
    128: "370e377d73f0ad0ac4a3f42dca1da1b8dbb345b3",
    512: "36b32dae4bf3658a151967b154389fa188968a35",
    1024: "8c630087ff3cfee63e666105de85c0bab0760766",
    2048: "e94ffee7846d7f55c1bf5efa8ec7372a336ac4b8",
    4096: "63b0181e1540d45922e2e405281a6da7125c8e2e",
}


def fetch_file(name: str, sha: str, size: int) -> None:
    """Check each file against the blob ID and length recorded in the original tree."""
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(name)
    dest = Path("upstream") / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(f"{BASE}/{name}", timeout=120) as response:
                data = response.read(size + 1)
            blob = hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest()
            if len(data) != size or blob != sha:
                raise OSError(f"Unexpected contents for {name}")
            dest.write_bytes(data)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    for name, info in json.loads(Path("upstream.json").read_text()).items():
        fetch_file(name, **info)
    for size, revision in REVISIONS.items():
        snapshot_download(
            repo_id=f"AI4Protein/ProSST-{size}",
            revision=revision,
            local_dir=f"data/ProSST-{size}",
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.py"],
        )
