"""End-to-end: render one real frame through scene_render_fire.py (needs data/ and output/ of the stool scene)."""
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import yaml
from PIL import Image

from conftest import REPO

pytestmark = [pytest.mark.gpu, pytest.mark.realdata, pytest.mark.slow]
CFG = os.path.join(REPO, "arguments", "my_scene.yaml")
OUT = os.path.join(REPO, "data", "test_render", "my_scene", "0150.png")
NEEDED = [CFG, os.path.join(REPO, "data", "my_scene", "point_cloud"), os.path.join(REPO, "output", "my_scene", "sim_output", "fuel", "fuel_150.npz")]


def render_frame(tmp_path, **overrides):
    cfg = yaml.safe_load(open(CFG))
    cfg.update(render_single=True, render_frame=150, render_camera=102, render_stride=1, **overrides)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    r = subprocess.run([sys.executable, "-m", "rendering.scene_render_fire", "-s", "data/my_scene", "-m", "data/my_scene",
                        "--data_device", "cpu", "--config_file", str(path)], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    fire_s = float(re.search(r"Average fire render time: ([0-9.]+)", r.stdout).group(1))
    img = np.asarray(Image.open(OUT).convert("RGB")).astype(np.float32)
    return img, fire_s


def psnr(a, b):
    return 10 * np.log10(255.0**2 / np.mean((a - b) ** 2))


@pytest.fixture(scope="module", autouse=True)
def need_data():
    if not all(os.path.exists(p) for p in NEEDED):
        pytest.skip("stool-scene data/output not present")


def test_light_downsampling_is_faster_and_visually_identical(tmp_path):
    full, t_full = render_frame(tmp_path, fire_light_downsample=1)
    fast, t_fast = render_frame(tmp_path, fire_light_downsample=4)
    p = psnr(full, fast)
    print(f"\nfire stage: {t_full:.2f}s -> {t_fast:.2f}s ({t_full / t_fast:.1f}x), PSNR {p:.1f} dB")
    assert p > 38.0, f"downsampled lighting differs visibly: {p:.1f} dB"
    assert t_fast < t_full / 3.0, f"expected >3x speed-up, got {t_full / t_fast:.1f}x"


def test_v2_pipeline_frame_has_no_clipped_yellow_slab(tmp_path):
    sys.path.insert(0, os.path.join(REPO, "tests", "quality"))
    import realism_metrics as rm

    img, _ = render_frame(tmp_path, fire_light_downsample=4)
    photo = np.asarray(Image.open(os.path.join(REPO, "data", "my_scene", "images", "00102.jpg")).convert("RGB"))
    m = rm.frame_metrics(img.astype(np.uint8), photo)
    assert m["flame_px"] > 5000
    assert m["green_dominant_frac"] < 0.02 and m["yellow_clip_frac"] < 0.10 and m["median_duv"] < 0.02, m
