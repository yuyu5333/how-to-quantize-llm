"""Pinned public sources and deterministic, disjoint calibration and test windows."""

import argparse
import re
import shutil
import urllib.request
from pathlib import Path

from ..audit import digest

MODEL = "Qwen/Qwen3-0.6B"
MODEL_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
DATASET = "Salesforce/wikitext"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
FILES = {
    "model/config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "model/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model/tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "model/model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "wiki/train.parquet": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "wiki/test.parquet": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
CALIBRATION = (32, 256)
LENGTHS = {"train": 2518423, "test": 299078}
CONTEXT = 512
BATCH = 4


HUB = "https://huggingface.co"


def url(name, endpoint=HUB):
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+/?", endpoint):
        raise ValueError("expected an HTTPS Hub origin without credentials or path")
    endpoint = endpoint.rstrip("/")
    if name.startswith("model/"):
        return f"{endpoint}/{MODEL}/resolve/{MODEL_REV}/{Path(name).name}"
    split = Path(name).stem
    return (
        f"{endpoint}/datasets/{DATASET}/resolve/{DATA_REV}/"
        f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
    )


def verify_inputs(root, download=False, endpoint=HUB):
    for name, expected in FILES.items():
        path = root / name
        if download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(path.suffix + ".part")
            request = urllib.request.Request(
                url(name, endpoint), headers={"User-Agent": "quantlab-qwen3/1.0"}
            )
            with urllib.request.urlopen(request, timeout=120) as src:
                with part.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
            if digest(part) != expected:
                raise ValueError(f"unexpected download for {name}")
            part.replace(path)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"missing or changed input {name}")


def calibration_starts(n):
    count, width = CALIBRATION
    if n < count * width:
        raise ValueError("not enough training data")
    # The center of each of 32 equal intervals, rounded down.
    return [((2 * i + 1) * n // count - width) // 2 for i in range(count)]


def windows(n, width=CONTEXT):
    """Include the tail whenever it has at least one next-token target."""
    if width < 2:
        raise ValueError("a window needs a target")
    for offset in range(0, n - 1, width):
        yield offset, min(n, offset + width)


def tokens(root, split):
    import pyarrow.parquet as parquet
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        root / "model", local_files_only=True, use_fast=True
    )
    rows = parquet.read_table(root / "wiki" / (split + ".parquet"), columns=["text"])
    corpus = "\n\n".join(rows.column("text").to_pylist())
    ids = tokenizer(corpus, add_special_tokens=False, verbose=False)["input_ids"]
    if len(ids) != LENGTHS[split]:
        raise ValueError(f"unexpected {split} token count")
    return torch.tensor(ids, dtype=torch.long)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--download",
        action="store_true",
        help="fetch missing files from the public Hub",
    )
    parser.add_argument(
        "--endpoint", default=HUB, help="optional HTTPS Hub mirror for downloads"
    )
    args = parser.parse_args()
    verify_inputs(args.root, args.download, args.endpoint)
    print(f"Verified {len(FILES)} public model and dataset files.")
