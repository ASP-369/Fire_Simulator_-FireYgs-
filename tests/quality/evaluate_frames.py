"""Realism metrics over a folder of rendered frames.

  python tests/quality/evaluate_frames.py <frames_dir> <fire_free_photo> [--every 5] [--out metrics.json]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realism_metrics import frame_metrics  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("frames_dir")
p.add_argument("photo")
p.add_argument("--every", type=int, default=5)
p.add_argument("--out", default=None)
a = p.parse_args()

photo = np.asarray(Image.open(a.photo).convert("RGB"))
files = sorted(glob.glob(os.path.join(a.frames_dir, "*.png")))[:: a.every]
rows = []
for f in files:
    im = np.asarray(Image.open(f).convert("RGB"))
    if im.shape != photo.shape:
        im = np.asarray(Image.fromarray(im).resize((photo.shape[1], photo.shape[0])))
    rows.append({"frame": os.path.basename(f), **frame_metrics(im, photo)})
keys = [k for k in rows[0] if k != "frame"]
summary = {k: float(np.nanmedian([r[k] for r in rows if k in r])) for k in keys}
print(f"{len(rows)} frames from {a.frames_dir}")
for k, v in summary.items():
    print(f"  median {k:20s} {v:.4f}")
if a.out:
    json.dump({"summary": summary, "frames": rows}, open(a.out, "w"), indent=1)
