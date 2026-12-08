# Fire renderer: original (sequential) vs v2 (batched / parallel)

How the fire rendering stage of `rendering/scene_render_fire.py` was rebuilt, and why it went from
**~2.2 hours to 5–10 minutes** for a full render run.

| | Original (v1) | v2 |
|---|---|---|
| Code | `rendering/volume_utils.py` (`render_image_fire_smoke`) | `rendering/fire_march.py` (`march_fire`) |
| Selected by | default | `fire_renderer: v2` in the scene YAML (`arguments/my_scene.yaml`) |
| Samples per ray | 128 coarse + 1024 importance = 1152, spread over `near..far` | 128, only inside the fire box |
| Fire pass per frame | **9.6 s** | **0.24 s** (≈40×) |
| Whole fire stage per frame (fire pass + fire lighting) | **22.4 s** | **1.3 s** (≈17×) |
| Peak GPU memory, fire pass | 3.8 GiB | bounded by a 6 M-sample chunk |
| Flame pixels clipped to flat yellow | 58 % | ~0 % |
| Distance to the blackbody colour curve (Duv) | 0.030 | 0.008 |

Per-frame numbers: RTX 4050 Laptop GPU, 468×839, `my_scene` frame 150 (`tests/README.md`,
`tests/baselines/reference_NVIDIA_GeForce_RTX_4050_Laptop_GPU.json`).

---

## 1. Where the fire stage sits in a frame

Both versions share this outer loop. Only the two red boxes changed.

```mermaid
flowchart TD
    A[For each simulated frame<br/>scene_render_fire.py] --> B[Load fuel_N.npz + occupancy_N.npz]
    B --> C[Update Gaussians<br/>burnt-away mask, carbonisation]
    C --> D[Rasterise plane Gaussians<br/>RGB + depth]
    D --> E[Fire pass<br/>ray-march the fuel volume]:::changed
    E --> F[Composite<br/>fire + scene x transmittance]
    F --> G[Fire lighting on the scene<br/>Phong from hot voxels]:::changed
    G --> H[Write PNGs<br/>render, depth, normal]
    H --> A

    classDef changed fill:#ffd6d6,stroke:#c0392b,stroke-width:2px
```

---

## 2. Original architecture (v1): sequential, nested loops

The fire pass walks the image in **strips of 64 columns** and, inside each strip, walks each ray's samples in
**batches of 128**. Every step depends on the transmittance left by the step before it, so the steps run one after
another.

```mermaid
flowchart TD
    S[Frame: 839 x 468 rays] --> L1{{"Loop 1: column strips<br/>for start in range(0, W, 64)<br/>8 strips"}}

    L1 --> C1["Coarse sampling<br/>128 uniform samples over near..far (3..7)<br/>grid_sample fuel"]
    C1 --> C2["Importance sampling<br/>vmap(vmap(sample_fn)) per ray:<br/>PDF -> CDF -> searchsorted<br/>1024 fine samples"]
    C2 --> C3["Concat + sort<br/>1152 t-values per ray"]
    C3 --> L2{{"Loop 2: sample batches<br/>for i in range(num_batches)<br/>8 batches of 128"}}

    L2 --> M1[grid_sample fuel]
    M1 --> M2[grid_sample temperature]
    M2 --> M3["temperature -> XYZ<br/>(101-entry table)"]
    M3 --> M4["density = sigma_a where fuel > 0<br/>(binary, deepcopy)"]
    M4 --> M5["T = T_prev x cumprod(1 - sigma dt)"]
    M5 --> M6[Accumulate fire XYZ + smoke]
    M6 --> M7["update_transmittance<br/>carry T into next batch"]
    M7 -->|next batch| L2
    M7 -->|strip done| W1[Write strip into fire_image]
    W1 -->|next strip| L1
    W1 --> X["XYZ -> RGB, ACES tonemap"]

    style C2 fill:#ffd6d6,stroke:#c0392b,stroke-width:2px
    style L1 fill:#fff3cd,stroke:#b7950b
    style L2 fill:#fff3cd,stroke:#b7950b
```

Fire lighting (after the composite) was a third sequential loop:

```mermaid
flowchart LR
    P["392,652 pixels<br/>(every pixel)"] --> L{{"for i in range(0, HW, 1024)<br/>384 batches"}}
    L --> Ph["phong_illumination<br/>batch x all hot voxel lights"]
    Ph -->|next batch| L
    Ph --> O[Specular map]
```

### Where the 9.6 s fire pass went

```mermaid
pie showData
    title v1 fire pass, one frame (seconds)
    "Importance sampling" : 6.714
    "Ray march (8 batches x 8 strips)" : 2.84
    "Coarse sampling" : 0.073
```

On top of that, the per-pixel lighting loop made up most of the rest of the 22.4 s fire stage.

### Why it was slow

* **Wasted samples.** 1152 samples per ray across the whole `near..far` range, while the fire occupies a small box.
  That is ~450 M volume lookups per frame, most of them in empty space.
* **Importance sampling cost more than rendering.** Building a PDF/CDF and running `searchsorted` per ray took 70 %
  of the fire pass.
* **Sequential dependency chain.** 8 strips × 8 sample batches = 64 small steps per frame, each carrying transmittance
  into the next one, so the GPU only ever saw a 839 × 64 × 128 slice at a time.
* **Lighting evaluated at every pixel**, 1024 pixels at a time.

It also had two correctness flaws, pinned by `tests/test_volume_renderer_contract.py`: density was binary (any fuel > 0
got full `sigma_a`, so flame cores blew out to flat yellow), and transmittance lost one sample's absorption at every
batch boundary.

---

## 3. v2 architecture: clip, then march every ray at once

v2 removes both inner loops. All rays are clipped to the fire's bounding box in one vectorised step, then sampled at a
fixed number of steps inside it. Transmittance along a ray becomes a prefix sum (`cumsum`), so every sample of every ray
in a chunk is computed in the same kernel launch. The only remaining loop is a memory guard: chunks of up to 6 M
samples (~46,875 rays, so ~9 chunks per frame).

```mermaid
flowchart TD
    S[Frame: 839 x 468 rays<br/>flattened to 392,652] --> PRE["Once per frame:<br/>stack fuel + temperature into one 2-channel volume<br/>build blackbody colour LUT (cached)"]
    PRE --> CH{{"Memory chunks only<br/>6 M samples each, ~9 chunks"}}

    subgraph PAR ["Fully parallel over all rays x 128 steps in the chunk"]
        direction TB
        B1["Ray-box slab test<br/>t0, t1 = entry/exit of fire box<br/>t1 = min(t1, Gaussian depth)"]
        B2["128 uniform steps in t0..t1"]
        B3["ONE grid_sample<br/>fuel + temperature together"]
        B4["tau = sigma x fuel x dt<br/>(continuous in fuel)"]
        B5["T_in = exp(-cumsum(tau))<br/>exact transmittance, prefix sum"]
        B6["alpha = 1 - exp(-tau)<br/>colour = LUT[temperature]"]
        B7["rgb = sum(T_in x alpha x colour)"]
        B1 --> B2 --> B3 --> B4 --> B5 --> B6 --> B7
    end

    CH --> PAR
    PAR -->|next chunk| CH
    PAR --> X["ACES tonemap + sRGB encode<br/>fire layer + transmittance"]

    style PAR fill:#d6f5d6,stroke:#1e8449,stroke-width:2px
```

Fire lighting in v2 runs on every 4th pixel in each direction and is upsampled, because fire light on a surface is
smooth (`fire_light_downsample: 4`, 42.8 dB PSNR against full-resolution lighting):

```mermaid
flowchart LR
    P["392,652 pixels"] --> D["Subsample every 4th row/col<br/>24,570 pixels (16x fewer)"]
    D --> L{{"24 batches of 1024"}}
    L --> Ph["phong_illumination"]
    Ph --> U["Bilinear upsample<br/>to 839 x 468"]
    U --> O[Specular map]
```

---

## 4. Side by side

```mermaid
flowchart LR
    subgraph V1 ["v1: sequential"]
        direction TB
        a1["8 column strips"] --> a2["coarse 128 samples"] --> a3["importance sampling<br/>1024 samples / ray"] --> a4["8 sample batches<br/>T carried batch to batch"] --> a5["lighting at all pixels<br/>384 batches"]
    end
    subgraph V2 ["v2: batched / parallel"]
        direction TB
        b1["all rays at once<br/>(~9 memory chunks)"] --> b2["clip to fire box"] --> b3["128 steps / ray<br/>one grid_sample"] --> b4["cumsum transmittance<br/>no batch-to-batch carry"] --> b5["lighting at 1/16 pixels<br/>24 batches + upsample"]
    end
    V1 -. "22.4 s / frame" .-> R1(("fire stage"))
    V2 -. "1.3 s / frame" .-> R2(("fire stage"))

    style V1 fill:#fdecea,stroke:#c0392b
    style V2 fill:#e9f7ef,stroke:#1e8449
```

| Change | Effect |
|---|---|
| Clip rays to the fire box, 128 fixed steps | ~450 M → ~50 M volume lookups per frame; no samples in empty space |
| Drop importance sampling | removes 70 % of the old fire pass (6.7 s) |
| `cumsum` + `exp` transmittance instead of batched `cumprod` with a carry | all samples of a ray in one kernel; also fixes the lost absorption at batch boundaries |
| Fuel and temperature in one 2-channel `grid_sample` | one volume lookup per sample instead of two |
| Continuous opacity + Kirchhoff emission + blackbody LUT normalised to peak flame temperature | flame core can no longer exceed the blackbody radiance: flat-yellow pixels 58 % → ~0 % |
| Lighting on 1/16 of the pixels, then upsample | 384 → 24 lighting batches per frame |

## 5. Parallel architecture and GPU programming (PAGP) concepts in this project

The project runs on the GPU at three levels: the fire simulation (Taichi kernels), the Gaussian rasteriser (hand-written
CUDA), and the fire renderer (PyTorch tensor ops, each one a CUDA kernel). The first two are the same in both
architectures. The renderer is where v1 and v2 differ, and the differences map directly onto PAGP concepts.

```mermaid
flowchart LR
    subgraph SIM ["Fire simulation<br/>simulation/fire_main.py (Taichi, GPU)"]
        s1["1 thread per voxel<br/>128^3 grid"]
    end
    subgraph RAS ["Gaussian rasteriser<br/>submodules/diff-plane-rasterization (CUDA C++)"]
        r1["1 thread per Gaussian, then<br/>1 block per 16x16 tile, 1 thread per pixel"]
    end
    subgraph FIRE ["Fire renderer<br/>rendering/ (PyTorch on CUDA)"]
        f1["v1: 1 thread per element of a<br/>839 x 64 x 128 slice, 64 slices in a row"]
        f2["v2: 1 thread per element of a<br/>~46,875 rays x 128 steps chunk"]
    end
    SIM -- "fuel_N.npz (disk)<br/>GPU -> host -> GPU" --> FIRE
    RAS -- "RGB + depth<br/>(stays on GPU)" --> FIRE
```

### 5.1 Concept-by-concept: v1 vs v2

| PAGP concept | v1 (sequential) | v2 (batched / parallel) |
|---|---|---|
| **Data parallelism (SIMT)** | Every ray is independent, but only a 839 × 64 strip × 128 samples is handed to the GPU at once | All rays × all 128 steps of a chunk in one launch; the GPU sees ~6 M independent samples |
| **Granularity / kernel-launch overhead** | Python loops issue the same chain of small kernels (`grid_sample`, `deepcopy`, masked writes, `cumprod`, `update_transmittance`) 8 strips × 8 batches = 64 times per frame; the GPU idles between launches | The same chain runs ~9 times per frame (once per memory chunk), each launch large enough to fill the GPU |
| **Loop-carried dependency** | Transmittance `T` is carried from batch to batch (`update_transmittance`), so batches cannot overlap | No carry: each ray's whole sample range is in one tensor, so the dependency is resolved inside a single scan |
| **Parallel prefix sum (scan)** | Multiplicative scan `cumprod(1 - σΔt)` per batch, then a serial carry | Additive scan in log space: `T = exp(-cumsum(τ))`. A sum-scan is the textbook parallel primitive and is numerically exact; the product form drifts at large `σΔt` |
| **Parallel reduction** | Partial sums per batch, accumulated across iterations | One `sum` over the 128 steps of every ray at once (`(T_in * alpha * colour).sum(1)`) |
| **Work efficiency** | 1152 samples per ray over `near..far` ≈ 450 M lookups per frame, mostly empty space | Ray–box clipping (slab test) first, then 128 samples inside the box ≈ 50 M lookups: ~9× less work before any speed-up from parallelism |
| **Branch divergence / load balance** | Importance sampling builds a PDF/CDF per ray and does a binary search (`searchsorted`): data-dependent memory access per thread; `torch.where` computes both the uniform and the importance branch and throws one away | Every thread runs the same fixed 128-step loop with no data-dependent branches. The slab test uses `min`/`max` instead of `if`. (Rays that miss the box still get 128 zero-length steps: uniform but wasted work) |
| **Memory-bound vs compute-bound** | Volume rendering is memory-bound. v1 adds traffic: two `deepcopy`s of each fuel batch, two separate `grid_sample` calls (fuel, temperature), a sort of 1152 values per ray | One `grid_sample` on a stacked 2-channel volume (shared coordinate math, one kernel), no copies, no sort |
| **Gather (texture-style) access** | Trilinear `grid_sample` = 8 gathered voxel reads per sample; neighbouring rays hit neighbouring voxels, so the L2 cache helps | Same gather, ~9× fewer of them |
| **Tiling / chunking for memory capacity** | Strips of 64 columns keep VRAM in check (3.8 GiB peak) | `max_samples_per_chunk = 6 M` caps every `[R, 128, …]` tensor; the chunk loop exists for memory, not for correctness |
| **Lookup tables (trade compute for memory)** | 101-entry temperature → XYZ table, XYZ → RGB at the end | 1024-entry temperature → linear-sRGB LUT, built once and cached (`_lut_cache`); per sample it is one gather + lerp, like a 1D texture in constant memory |
| **Amdahl's law** | Fire stage 22.4 s = 9.6 s fire pass + ~12.8 s outside it (mostly the per-pixel lighting loop) | Making only the fire pass 40× faster gives 0.24 + 12.8 ≈ 13 s, so just **1.7×** overall. The serial part has to shrink too, so lighting was cut 16× (below), giving 1.3 s (**17×**) |
| **Reduce resolution where the signal is smooth** | Lighting at all 392,652 pixels, 384 sequential batches | Lighting at 24,570 pixels (every 4th row/column), 24 batches, then a bilinear upsample (42.8 dB PSNR) |
| **Asynchronous execution and timing** | CUDA kernels launch asynchronously, so naive wall-clock timing is wrong | The benchmarks call `torch.cuda.synchronize()` around every timed phase (`tests/bench/bench_fire_pass.py`) and do a warm-up run first (CUDA context, kernel caching, allocator) |

The scan change is the core of the v2 speed-up:

```mermaid
flowchart TB
    subgraph A ["v1: serial chain across batches"]
        direction LR
        a1["batch 1<br/>cumprod"] -- "T carry" --> a2["batch 2<br/>cumprod"] -- "T carry" --> a3["..."] -- "T carry" --> a4["batch 8<br/>cumprod"]
    end
    subgraph B ["v2: one scan per ray, all rays in parallel"]
        direction LR
        b1["τ for 128 steps<br/>(all rays)"] --> b2["cumsum<br/>(parallel scan)"] --> b3["exp(-·)<br/>elementwise"] --> b4["sum over steps<br/>(parallel reduction)"]
    end
    A ~~~ B
```

### 5.2 GPU concepts in the shared parts (same in v1 and v2)

**Fire simulation: `simulation/fire_main.py` (Taichi, `ti.init(arch=ti.gpu)`)**

| Concept | Where |
|---|---|
| Implicit data parallelism | The outermost `for i, j, k in field:` of every `@ti.kernel` is compiled to a GPU kernel with one thread per voxel of the 128³ grid. Separate top-level loops in one kernel run one after another, with an implicit barrier between them |
| Double buffering (ping-pong) | `TexPair.cur` / `.nxt` plus `swap()` for velocity, pressure, density, temperature, fuel: threads read one buffer and write the other, so there are no read-after-write races |
| Gather instead of scatter | Semi-Lagrangian advection (`advect_semi_l`): each voxel traces back along the velocity (RK2) and *reads* the old field there. Every thread writes only its own cell, so no atomics are needed |
| Stencil computation | Divergence and the pressure solve use the 6-neighbour Laplacian stencil |
| Red–black (checkerboard) ordering | `Gauss_Seidel` updates cells where `(i+j+k)` is even in one parallel loop, then the odd cells in a second loop. Each colour depends only on the other colour, so a normally sequential Gauss–Seidel sweep becomes two fully parallel half-sweeps |
| Parallel reduction | The residual (`residual += ...` inside a Taichi loop) is turned into an atomic reduction automatically |
| Host–device synchronisation | `Gauss_Seidel` returns the residual to Python every iteration to test convergence, which forces a GPU → host sync per iteration. `save_npz` copies each field to the host (`to_numpy()`) every frame |

**Gaussian rasteriser: `submodules/diff-plane-rasterization/cuda_rasterizer/` (CUDA C++)**

```mermaid
flowchart LR
    G["N Gaussians"] --> P["preprocessCUDA<br/>1 thread per Gaussian:<br/>project, cull, count tiles"]
    P --> S1["cub::DeviceScan::InclusiveSum<br/>prefix sum -> write offsets"]
    S1 --> D["duplicateWithKeys<br/>key = tile ID | depth (64-bit)"]
    D --> S2["cub::DeviceRadixSort::SortPairs<br/>parallel radix sort"]
    S2 --> R["identifyTileRanges<br/>start/end per tile"]
    R --> K["renderCUDA<br/>1 block = 16x16 tile<br/>1 thread = 1 pixel"]
    K --> SH["__shared__ batches of Gaussians<br/>loaded cooperatively, block.sync()"]
    SH --> E["__syncthreads_count(done)<br/>early exit when all pixels are opaque"]
```

| Concept | Where |
|---|---|
| Thread hierarchy (grid → block → thread) | `BLOCK_X = BLOCK_Y = 16`: one 256-thread block per screen tile, one thread per pixel (`config.h`, `forward.cu`) |
| Prefix sum for allocation | `InclusiveSum` over "tiles touched per Gaussian" gives each thread its write offset, so variable-length output is written without atomics |
| Parallel sorting | 64-bit keys `(tile ID, depth)` sorted with `cub::DeviceRadixSort`: depth order inside each tile in one global sort |
| Shared memory | Each block loads a batch of Gaussians (id, 2D position, conic/opacity) from global into `__shared__` memory once, and all 256 pixel threads reuse it |
| Barrier synchronisation | `block.sync()` after each cooperative load |
| Warp/block voting and early termination | `__syncthreads_count(done)`: the block stops as soon as every pixel's transmittance is saturated |
| Same compositing maths | Per-pixel front-to-back alpha blending with a running `T`, the same transmittance idea as the fire pass, solved here with one thread per pixel looping over sorted Gaussians |

### 5.3 What is *not* parallel (and could be next)

* **Frames are rendered one after another.** Each frame depends only on its own `fuel_N.npz`, so frames are
  independent. The loop in `scene_render_fire.py` is still serial, and per-frame disk I/O (`np.load` → `.to(cuda)`)
  and PNG writes (`.cpu()`, which forces a sync) are not overlapped with GPU work. CUDA streams or a background I/O
  thread would hide that time.
* **Simulation → renderer goes through disk.** Fields are copied GPU → host → `.npz` → host → GPU instead of staying
  on the GPU.
* **v2 still marches rays that miss the fire box** (128 zero-length steps). Compacting the rays that hit the box
  before the march would remove that work, at the cost of an index gather/scatter.

---

## 6. Using it

```yaml
# arguments/<scene>.yaml — remove these lines to fall back to the original renderer
fire_renderer: v2
fire_steps: 128
fire_sigma: 2.5
fire_intensity: 1.0
fire_wb: 3500
fire_edge_fade: 0.12
fire_light_downsample: 4
```

Both renderers run against the same contract suite (`tests/test_volume_renderer_contract.py`); v2's physics is checked
in `tests/test_fire_march.py`. Benchmarks: `tests/bench/bench_fire_pass.py` (v1, frozen copy) and
`tests/bench/render_v2_frame.py` (v2).
