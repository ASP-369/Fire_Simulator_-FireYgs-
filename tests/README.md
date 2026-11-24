# Tests for the fire renderer

Run (WSL, fierygs venv): `python -m pytest -q`   (about 6 s, needs a CUDA GPU)

| File | What it pins |
|---|---|
| `test_volume_renderer_contract.py` | Beer-Lambert transmittance, depth occlusion, determinism, box-clipping invariance, valid ranges. Runs against every renderer in `RENDERERS` (`tests/helpers.py`), so a faster rewrite must pass the same tests. |
| `test_realism_metrics.py` | The measuring tools themselves (blackbody colours sit on the Planckian locus, neon/green is flagged, mask maths). |
| `quality/evaluate_frames.py` | Realism metrics over a folder of frames: clipped-yellow fraction, green-dominance, Duv to the blackbody locus, texture. |
| `bench/bench_fire_pass.py` | Frozen copy of the original fire pass: warm-up + CUDA-synchronised timing, per-phase split, peak GPU memory, golden image. |

Known flaws of the ORIGINAL renderer are pinned the other way round: the reference must STILL show them
(`reference_keeps_flaw`), every other renderer must not. This keeps the reference frozen and proves the fix is real:

* `test_opacity_follows_fuel_amount`: reference density is binary (any fuel > 0 gets full sigma_a).
* `test_result_does_not_depend_on_sample_batching`: reference loses ~0.4 % transmittance at batch boundaries.

`test_fire_march.py` tests the v2 renderer (`rendering/fire_march.py`) against analytic physics: Kirchhoff thin and thick
limits, bounded emission, exact exponential transmittance, step-count convergence, colour LUT, edge fade, speed budget.
`test_e2e_pipeline_frame.py` (`-m slow`, needs the stool scene) renders a real frame through `scene_render_fire.py`.

Test the tests: mutate `fire_march.py` in a throw-away copy (binary density, wrong transmittance, no depth clipping,
...) and confirm the suite fails. 8/8 deliberate bugs were caught; the first version caught only 4/6, which led to the
two extra tests `optically_thick` and `intensity_scales`.

Results on the RTX 4050 (468x839, frame 150): fire pass 9.6 s -> 0.24 s; pipeline fire stage 22.4 s -> 1.3 s
(with `fire_light_downsample: 4`, PSNR 42.8 dB vs full lighting); clipped-yellow flame pixels 58 % -> ~0 %;
distance to the blackbody colour curve 0.030 -> 0.008.

Baselines: `tests/baselines/`. Golden images are written to `tests/golden/` (git-ignored; regenerate with the bench script).
