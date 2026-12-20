"""Store each series and its heart mask locally, so that new measurements take seconds. Never committed: it holds pixels."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pydicom

HERE = Path(__file__).resolve().parent
EXCLUDE = {"Patient-KP"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True, type=Path, help="product repository")
    ap.add_argument("--data", required=True, type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.core / "core"))
    from cinescout_core.ingest import read_folder
    from cinescout_core.segment import Segmenter
    out = HERE / "cache.local"
    out.mkdir(exist_ok=True)
    folders = sorted(p for p in a.data.iterdir() if p.is_dir() and p.name not in EXCLUDE)
    for k, folder in enumerate(folders, 1):
        target = out / f"P{k:02d}.npz"
        if target.exists():
            continue
        series, _ = read_folder(str(folder))
        te = float(pydicom.dcmread(next(p for p in folder.iterdir() if p.is_file()), stop_before_pixels=True).EchoTime)
        np.savez_compressed(target, images=np.stack(series.images), numbers=series.instance_numbers, te=te,
                            mask=Segmenter.shared().consensus(series.images))
        print(target.name, flush=True)


if __name__ == "__main__":
    main()
