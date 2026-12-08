"""Fallback flame video from a generative AI API, for when fast_fire.py runs past its time budget.

Providers (--provider auto picks gemini when a Gemini key is set, else openai):

  gemini  1. Veo image-to-video: one sharp frame of the input video plus a prompt -> a generated video of the
             object catching fire (a real video model, ~1-3 min). The newest available Veo model is picked
             automatically, preferring the "fast" variants; override with --veo_model.
          2. If Veo is not available to the key (tier, quota, region, safety filter), a Gemini image model
             paints three fire stages into the frame and they are animated locally (see "stages" below).
  openai  OpenAI has no video model any more (Sora 2 was shut down on 2026-09-24), so this is always the
          "stages" method with an OpenAI image model (gpt-image-2).

  stages  The frame is edited 3 times in parallel (fire catching, burning, fully ablaze). Locally, only the
          pixels the model changed are kept, so the room stays exactly the original frame; the stages are
          blended over time with flicker and rising heat shimmer and written as H.264. A 2D effect from one
          viewpoint, not a physical simulation.

  python fallback_video.py --video output/Cabin_New.mp4 --object chair --out output/cabin/fallback/cabin_fire_ai.mp4
  python fallback_video.py --image data/cabin/images/00075.jpg --object chair --out fire.mp4 --provider gemini

Keys are read from the environment or from .env in the repo root:
  GEMINI_API_KEY=...   (or GOOGLE_API_KEY)     OPENAI_API_KEY=sk-...
"""
import argparse
import base64
import concurrent.futures as cf
import io
import os
import re
import sys
import time

import cv2
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
OPENAI = "https://api.openai.com/v1"
GEMINI = "https://generativelanguage.googleapis.com/v1beta"

STAGES = [
    "small flames have just caught on the {obj}: a few low orange flames and glowing edges on one part of it",
    "the {obj} is burning strongly: tall bright orange-yellow flames rise from it and lick upward, some dark smoke",
    "the {obj} is fully ablaze: large roaring flames cover it, parts of it are charred black with glowing embers, "
    "thick smoke rises above the flames",
]
EDIT_PROMPT = ("Edit this photo so that {stage}. Keep everything else exactly as in the photo: same camera angle, "
               "framing, room, objects and colours. Photorealistic fire, as if photographed by the same phone "
               "camera; the fire casts warm orange light on nearby surfaces. No people, no text, no firefighters.")
VIDEO_PROMPT = ("Static camera, the exact scene of this photo. The {obj} catches fire: small flames start on it, "
                "then grow into tall, roaring orange-yellow flames that spread over the whole {obj}, with dark smoke "
                "rising and parts of it charring black. The flames flicker realistically and cast moving orange light "
                "on the floor and nearby walls. Everything else in the room stays still. Photorealistic, like a phone "
                "video. No people, no text.")


class QuotaError(RuntimeError):
    pass


def get_key(*names):
    env = {}
    p = os.path.join(REPO, ".env")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            m = re.match(r"\s*([A-Z_]+)\s*=\s*(\S+)", line)
            if m:
                env[m.group(1)] = m.group(2).strip("'\"")
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
        if env.get(n):
            return env[n]
    return None


def sharp_middle_frame(video, window=0.2, samples=15):
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        sys.exit(f"cannot read {video}")
    best, score = None, -1
    for idx in np.linspace(n * (0.5 - window / 2), n * (0.5 + window / 2), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if ok:
            s = cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            if s > score:
                best, score = f, s
    return best


def jpeg_b64(img_bgr, max_side=1280):
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_side:
        k = max_side / max(h, w)
        img_bgr = cv2.resize(img_bgr, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode()


# ----------------------------------------------------------------------------------------------- Gemini

def gemini_req(method, url, key, **kw):
    import httpx
    r = httpx.request(method, url, headers={"x-goog-api-key": key}, timeout=kw.pop("timeout", 120), **kw)
    if r.status_code == 429 or "RESOURCE_EXHAUSTED" in r.text[:500]:
        if "FreeTier" in r.text:
            raise QuotaError("this Gemini key is on the free tier, which has no quota for image or video generation "
                             "(Veo, Gemini image models). Enable billing for the key's project in Google AI Studio "
                             "(https://aistudio.google.com/apikey -> Set up billing) and rerun.")
        raise QuotaError(f"Gemini quota/rate limit ({r.status_code}): {r.text[:300]}")
    return r


def gemini_models(key):
    models, token = [], None
    while True:
        r = gemini_req("GET", f"{GEMINI}/models", key, params={"pageSize": 1000, **({"pageToken": token} if token else {})})
        if r.status_code != 200:
            raise RuntimeError(f"Gemini key rejected listing models ({r.status_code}): {r.text[:300]}")
        j = r.json()
        models += [(m["name"].split("/", 1)[1], m.get("supportedGenerationMethods", [])) for m in j.get("models", [])]
        token = j.get("nextPageToken")
        if not token:
            return models


def _version(name):
    m = re.search(r"(\d+(?:\.\d+)?)", name)
    return float(m.group(1)) if m else 0.0


def pick_veo(models):
    veo = [n for n, meth in models if n.startswith("veo") and "predictLongRunning" in meth]
    # newest version first; within a version prefer "fast" (speed matters for a fallback), then GA over preview
    return sorted(veo, key=lambda n: (-_version(n), "fast" not in n, "preview" in n))


def pick_gemini_image(models):
    img = [n for n, meth in models if "image" in n and n.startswith("gemini") and "generateContent" in meth]
    return sorted(img, key=lambda n: (-_version(n), "flash" not in n, "preview" in n))


def gemini_veo(key, model, img_bgr, prompt, out, log, timeout_s=600):
    h, w = img_bgr.shape[:2]
    b64 = jpeg_b64(img_bgr)
    params = {"aspectRatio": "9:16" if h > w else "16:9"}
    # The Gemini API has accepted two shapes for the input image; try the documented one first.
    shapes = [{"bytesBase64Encoded": b64, "mimeType": "image/jpeg"}, {"inlineData": {"mimeType": "image/jpeg", "data": b64}}]
    r = None
    for shape in shapes:
        body = {"instances": [{"prompt": prompt, "image": shape}], "parameters": params}
        r = gemini_req("POST", f"{GEMINI}/models/{model}:predictLongRunning", key, json=body)
        if r.status_code == 200:
            break
        if r.status_code != 400:
            break
        log(f"  Veo rejected the request ({r.text[:160]}); trying the other image format")
    if r.status_code != 200:
        raise RuntimeError(f"Veo request failed ({r.status_code}): {r.text[:400]}")
    op = r.json()["name"]
    log(f"  Veo job started ({op.split('/')[-1]}); waiting for the video")
    t0 = time.time()
    while True:
        time.sleep(10)
        j = gemini_req("GET", f"{GEMINI}/{op}", key).json()
        if j.get("done"):
            break
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"Veo did not finish within {timeout_s}s")
    if "error" in j:
        raise RuntimeError(f"Veo job failed: {j['error']}")
    resp = j.get("response", {}).get("generateVideoResponse", {})
    samples = resp.get("generatedSamples") or []
    if not samples:
        raise RuntimeError(f"Veo returned no video (filtered?): {str(resp)[:400]}")
    uri = samples[0]["video"]["uri"]
    import httpx
    with httpx.stream("GET", uri, headers={"x-goog-api-key": key}, follow_redirects=True, timeout=300) as s:
        s.raise_for_status()
        with open(out, "wb") as f:
            for chunk in s.iter_bytes():
                f.write(chunk)
    log(f"  Veo video saved ({os.path.getsize(out) / 1e6:.1f} MB) after {time.time() - t0:.0f}s")


def gemini_edit(key, model, img_bgr, prompt, log):
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": "image/jpeg", "data": jpeg_b64(img_bgr, 1536)}},
                                    {"text": prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]}}
    for attempt in range(3):
        t = time.time()
        r = gemini_req("POST", f"{GEMINI}/models/{model}:generateContent", key, json=body, timeout=300)
        if r.status_code == 200:
            for cand in r.json().get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    data = (part.get("inlineData") or part.get("inline_data") or {}).get("data")
                    if data:
                        log(f"  edit done in {time.time() - t:.0f}s")
                        return cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
            raise RuntimeError(f"Gemini returned no image (filtered?): {r.text[:300]}")
        if r.status_code in (500, 502, 503, 504):
            time.sleep(5 * (attempt + 1))
            continue
        raise RuntimeError(f"Gemini image edit failed ({r.status_code}): {r.text[:300]}")
    raise RuntimeError("Gemini image edit failed after retries")


# ----------------------------------------------------------------------------------------------- OpenAI

def openai_size(h, w):
    r = w / h
    return (1024, 1536) if r < 0.85 else (1536, 1024) if r > 1.18 else (1024, 1024)  # (w, h)


def openai_edit(key, model, img_bgr, prompt, quality, log):
    import httpx
    h, w = img_bgr.shape[:2]
    sw, sh = openai_size(h, w)
    buf = cv2.imencode(".png", cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA))[1].tobytes()
    data = {"model": model, "prompt": prompt, "size": f"{sw}x{sh}", "quality": quality, "n": "1",
            "input_fidelity": "high"}
    for attempt in range(4):
        t = time.time()
        r = httpx.post(f"{OPENAI}/images/edits", headers={"Authorization": f"Bearer {key}"}, data=data,
                       files={"image": ("frame.png", io.BytesIO(buf), "image/png")}, timeout=400)
        if r.status_code == 200:
            b = base64.b64decode(r.json()["data"][0]["b64_json"])
            log(f"  edit done in {time.time() - t:.0f}s")
            return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        msg = r.text[:300]
        bad = re.search(r"[Uu]nknown parameter: '?(\w+)|param\"?: \"?(\w+)", msg)
        p = bad and (bad.group(1) or bad.group(2))
        if r.status_code == 400 and p in data and p not in ("model", "prompt"):
            log(f"  API rejected parameter '{p}', retrying without it")
            data.pop(p)
            continue
        if "insufficient_quota" in msg or "no credits" in msg or "billing" in msg.lower():
            raise QuotaError("OpenAI account has no credits left: add credits at "
                             "https://platform.openai.com/settings/organization/billing and rerun")
        if r.status_code in (429, 500, 502, 503, 504):
            log(f"  API {r.status_code}, retrying: {msg[:120]}")
            time.sleep(5 * (attempt + 1))
            continue
        raise RuntimeError(f"image edit failed ({r.status_code}): {msg}")
    raise RuntimeError("image edit failed after retries")


# ----------------------------------------------------------------------------------------------- stages animation

def fire_mask(orig, edit):
    """Soft mask of what the model changed (flames, smoke, glow); 0 = keep the original pixel."""
    d = np.abs(edit.astype(np.float32) - orig.astype(np.float32)).max(2)
    m = np.clip((d - 22) / 45, 0, 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), 6)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def animate(orig, keys, masks, out, seconds, fps, log):
    import imageio_ffmpeg
    H, W = orig.shape[:2]
    H2, W2 = H // 2 * 2, W // 2 * 2
    n = int(seconds * fps)
    o = orig.astype(np.float32)
    # Timeline: hold the original briefly, then blend through the stages; the last stage holds to the end.
    times = np.linspace(0.08, 0.8, len(keys) + 1)[1:] * seconds  # time each stage is fully reached
    starts = np.concatenate([[0.08 * seconds], times[:-1]])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rng = np.random.default_rng(0)
    phase = cv2.GaussianBlur(rng.random((H // 16 + 1, W // 16 + 1)).astype(np.float32), (0, 0), 1.5)
    phase = cv2.resize(phase, (W, H)) * 12.0
    wr = imageio_ffmpeg.write_frames(out, (W2, H2), fps=fps, codec="libx264", pix_fmt_out="yuv420p", quality=8,
                                     macro_block_size=1)
    wr.send(None)
    for f in range(n):
        t = f / fps
        layer, mask = o.copy(), np.zeros((H, W), np.float32)
        for k in range(len(keys)):
            w = smoothstep((t - starts[k]) / (times[k] - starts[k]))
            if w <= 0:
                break
            layer = layer * (1 - w) + keys[k] * w
            mask = mask * (1 - w) + masks[k] * w
        if mask.max() > 0.01:
            # rising heat shimmer: displacement that travels upward through the flame region
            dx = 1.6 * np.sin(0.045 * yy + 9.0 * t + phase) * mask
            dy = 2.2 * np.sin(0.06 * yy + 11.0 * t + 0.7 * phase) * mask
            layer = cv2.remap(layer.astype(np.float32), (xx + dx).astype(np.float32), (yy + dy).astype(np.float32),
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            # flicker: brightness of the flame layer varies in space and time
            flick = 1.0 + 0.10 * np.sin(13.0 * t + phase) + 0.06 * np.sin(29.0 * t + 1.7 * phase)
            fire = o + (layer - o) * flick[..., None]
            img = o * (1 - mask[..., None]) + fire * mask[..., None]
            img *= 1.0 + 0.025 * mask.mean() * np.sin(17.0 * t)  # the whole room pulses slightly with the fire
        else:
            img = o
        frame = np.clip(img[:H2, :W2, ::-1], 0, 255).astype(np.uint8)  # BGR -> RGB
        wr.send(np.ascontiguousarray(frame))
    wr.close()
    log(f"wrote {out} ({n} frames, {seconds:.0f}s at {fps} fps, {W2}x{H2})")


def stages_video(edit_fn, orig, obj, out, seconds, fps, log):
    h, w = orig.shape[:2]
    out_dir = os.path.dirname(os.path.abspath(out))
    with cf.ThreadPoolExecutor(len(STAGES)) as ex:
        futs = [ex.submit(edit_fn, EDIT_PROMPT.format(stage=s.format(obj=obj))) for s in STAGES]
        edits = [f.result() for f in futs]
    keys, masks = [], []
    for i, e in enumerate(edits):
        e = cv2.resize(e, (w, h), interpolation=cv2.INTER_AREA)
        m = fire_mask(orig, e)
        cv2.imwrite(os.path.join(out_dir, f"stage_{i + 1}.jpg"), e)
        log(f"stage {i + 1}: model changed {100 * (m > 0.5).mean():.1f}% of the frame")
        keys.append(e.astype(np.float32))
        masks.append(m)
    animate(orig, keys, masks, out, seconds, fps, log)


# ----------------------------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", help="frame to set on fire")
    g.add_argument("--video", help="take the sharpest frame near the middle of this video")
    p.add_argument("--object", default="the object", help="what should burn, e.g. 'chair'")
    p.add_argument("--out", required=True, help="output .mp4")
    p.add_argument("--provider", default="auto", choices=["auto", "gemini", "openai"])
    p.add_argument("--no_veo", action="store_true", help="gemini: skip Veo, use the image-stages method")
    p.add_argument("--veo_model", default=None, help="gemini: Veo model id (default: newest fast one available)")
    p.add_argument("--image_model", default=None, help="image model for the stages method")
    p.add_argument("--quality", default="medium", choices=["low", "medium", "high"], help="openai image quality")
    p.add_argument("--seconds", type=float, default=8.0, help="stages method: video length")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--max_side", type=int, default=1280, help="stages method: output long side in pixels")
    a = p.parse_args()

    t0 = time.time()
    log = lambda m: print(f"[fallback +{time.time() - t0:5.0f}s] {m}", flush=True)
    orig = cv2.imread(a.image) if a.image else sharp_middle_frame(a.video)
    if orig is None:
        sys.exit("could not read the input frame")
    h, w = orig.shape[:2]
    if max(h, w) > a.max_side:
        k = a.max_side / max(h, w)
        orig = cv2.resize(orig, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(a.out)), "input_frame.jpg"), orig)
    obj = a.object

    gkey = get_key("GEMINI_API_KEY", "GOOGLE_API_KEY")
    okey = get_key("OPENAI_API_KEY")
    provider = a.provider if a.provider != "auto" else ("gemini" if gkey else "openai")
    if provider == "gemini" and not gkey:
        sys.exit("No Gemini key: put GEMINI_API_KEY=... in .env (or set it in the environment)")
    if provider == "openai" and not okey:
        sys.exit("No OpenAI key: put OPENAI_API_KEY=... in .env (or set it in the environment)")

    if provider == "gemini":
        models = gemini_models(gkey)
        if not a.no_veo:
            veos = [a.veo_model] if a.veo_model else pick_veo(models)
            log(f"Veo models available: {veos or 'none'}")
            for vm in veos[:2]:
                try:
                    log(f"gemini {vm}: image-to-video of the {obj} catching fire")
                    gemini_veo(gkey, vm, orig, VIDEO_PROMPT.format(obj=obj), a.out, log)
                    log("done")
                    return
                except Exception as e:  # tier/quota/region/safety: try the next model, then the stages method
                    log(f"  {vm} failed: {e}")
        imgs = [a.image_model] if a.image_model else pick_gemini_image(models)
        if not imgs:
            sys.exit("This Gemini key has no Veo or image-editing model available")
        log(f"gemini {imgs[0]}: {len(STAGES)} fire stages of the {obj}, animated locally")
        stages_video(lambda pr: gemini_edit(gkey, imgs[0], orig, pr, log), orig, obj, a.out, a.seconds, a.fps, log)
    else:
        model = a.image_model or "gpt-image-2"
        log(f"openai {model}: {len(STAGES)} fire stages of the {obj}, animated locally")
        stages_video(lambda pr: openai_edit(okey, model, orig, pr, a.quality, log), orig, obj, a.out, a.seconds, a.fps, log)
    log("done")


if __name__ == "__main__":
    try:
        main()
    except QuotaError as e:
        sys.exit(f"[fallback] {e}")
