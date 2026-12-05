"""Prepare the public multivariate PatchTST benchmarks and their chronological splits."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import numpy as np


DATA_ROOT = Path("data/datasets/patchtst")
REVISION = "2b66e59ee19dac8f6f19fb5d4997f289fdfea357"
SOURCE = f"https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/{REVISION}"
FILES = {
    **{name: (f"ETT-small/{name}.csv", 7) for name in ("ETTh1", "ETTh2", "ETTm1", "ETTm2")},
    "Weather": ("weather/weather.csv", 21),
    "Electricity": ("electricity/electricity.csv", 321),
    "Traffic": ("traffic/traffic.csv", 862),
    "ILI": ("illness/national_illness.csv", 7),
}


def split_ends(name, rows):
    if name.startswith("ETT"):
        month = 30 * 24 * (4 if name.startswith("ETTm") else 1)
        ends = (12 * month, 16 * month, 20 * month)
    else:
        ends = (int(.7 * rows), rows - int(.2 * rows), rows)
    if not 0 < ends[0] < ends[1] < ends[2] <= rows:
        raise ValueError(f"Invalid chronological split for {name} with {rows} rows")
    return ends


def prepare(name, root):
    relative, channels = FILES[name]
    root.mkdir(exist_ok=True, parents=True)
    output = root / f"{name}.npy"
    manifest = root / f"{name}.json"
    if output.is_file() and manifest.is_file():
        meta = json.loads(manifest.read_text())
        if meta["source_revision"] == REVISION and list(np.load(output, mmap_mode="r").shape) == meta["shape"]:
            return
    with TemporaryDirectory(dir=root) as work:
        work = Path(work)
        source = work / "source.csv"
        url = f"{SOURCE}/{relative}"
        urlretrieve(url, source)
        with source.open(encoding="utf-8-sig", newline="") as stream:
            names = next(csv.reader(stream))
        if len(names) != channels + 1 or names[0].lower() != "date":
            raise ValueError(f"Unexpected columns in {name}: {names[:3]} ({len(names)} columns)")
        values = np.loadtxt(source, delimiter=",", skiprows=1, usecols=range(1, channels + 1))
        if not np.isfinite(values).all():
            raise ValueError(f"Missing or nonfinite observations in {name}")
        ends = split_ends(name, len(values))
        train = values[:ends[0]]
        center, scale = train.mean(axis=0), train.std(axis=0)
        scale[scale == 0] = 1
        data = ((values - center) / scale).astype(np.float32)
        np.save(work / "values.npy", data)
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        meta = {"dataset": name, "url": url, "source_revision": REVISION, "csv_sha256": digest,
                "shape": list(data.shape), "channels": names[1:], "split_ends": ends,
                "train_mean": center.tolist(), "train_scale": scale.tolist()}
        (work / "meta.json").write_text(json.dumps(meta) + "\n")
        (work / "values.npy").replace(output)
        (work / "meta.json").replace(manifest)
    print(f"{name}: {data.shape}, split ends {ends}, sha256 {digest}", flush=True)


def origins(ends, context, horizon, split):
    start, end = {"train": (context, ends[0]), "validation": (ends[0], ends[1]),
                  "test": (ends[1], ends[2])}[split]
    if start < context or end - horizon < start:
        raise ValueError(f"No complete {split} windows for context {context}, horizon {horizon}")
    return np.arange(start, end - horizon + 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", choices=FILES, nargs="+")
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    for dataset in args.datasets:
        prepare(dataset, args.root)
