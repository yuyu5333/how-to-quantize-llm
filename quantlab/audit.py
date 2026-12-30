"""Plain-data manifests. Hashes bind files from a run, without authenticating the author."""

import hashlib
import json
import re
from pathlib import Path


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def no_duplicates(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=no_duplicates
    )


def write_json(path, obj):
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")


def require_same(actual, expected, label):
    # JSON distinguishes booleans from integers. Python thinks False == 0.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"incompatible {label}")


def save_manifest(folder, protocol, names):
    files = {name: digest(folder / name) for name in names}
    write_json(folder / "manifest.json", {"protocol": protocol, "sha256": files})


def check_manifest(folder, expected, names):
    """The caller specifies every allowed path. Never follow paths from the manifest."""
    record = read_json(folder / "manifest.json")
    if not isinstance(record, dict) or set(record) != {"protocol", "sha256"}:
        raise ValueError("unexpected manifest schema")
    require_same(record["protocol"], expected, "run settings")
    files = record["sha256"]
    if not isinstance(files, dict) or set(files) != set(names):
        raise ValueError("wrong file inventory")
    for name in names:
        path = folder / name
        if path.is_symlink() or not path.is_file() or digest(path) != files[name]:
            raise ValueError(f"missing or changed file: {name}")


def gpu_name(name):
    if not isinstance(name, str) or not re.fullmatch(
        r"NVIDIA [A-Za-z0-9 .+-]{2,60}", name
    ):
        raise ValueError("expected a GPU product name")
    return name
