# Tests for the fire renderer

Run (WSL, fierygs venv): `python -m pytest -q`   (about 6 s, needs a CUDA GPU)

| File | What it pins |
|---|---|
| `test_volume_renderer_contract.py` | Beer-Lambert transmittance, depth occlusion, determinism, box-clipping invariance, valid ranges. Runs against every renderer in `RENDERERS` (`tests/helpers.py`), so a faster rewrite must pass the same tests. |
| `test_realism_metrics.py` | The measuring tools themselves (blackbody colours sit on the Planckian locus, neon/green is flagged, mask maths). |
| `quality/evaluate_frames.py` | Realism metrics over a folder of frames: clipped-yellow fraction, green-dominance, Duv to the blackbody locus, texture. |
| `bench/bench_fire_pass.py` | Frozen copy of the original fire pass: warm-up + CUDA-synchronised timing, per-phase split, peak GPU memory, golden image. |

Two strict `xfail` tests (`-m target`) document known flaws of the current renderer. When a fix lands they
turn into XPASS and fail the suite until the marker is removed, so a fix cannot go unnoticed:

* `test_opacity_follows_fuel_amount`: density is binary (any fuel > 0 gets full sigma_a).
* `test_result_does_not_depend_on_sample_batching`: ~0.4 % transmittance error from batching.

Baselines: `tests/baselines/`. Golden images are written to `tests/golden/` (git-ignored; regenerate with the bench script).
