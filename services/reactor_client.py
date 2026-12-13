"""Module B: FastPAN2 image-to-video via Reactor, guardrail retry, mock mode, run cache."""
import io
import json
import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps

from services.prompt_compiler import sanitize

log = logging.getLogger(__name__)
W, H, FPS = 1248, 704, 24  # FastPAN2 native landscape output; num_frames must be 4k+1
ROOT = Path(__file__).resolve().parent.parent
RUNS, DEMO = ROOT / "cache" / "runs", ROOT / "cache" / "demo_run"


class GuardrailError(Exception):
    pass


def mock_mode() -> bool:
    return os.getenv("MOCK_MODE", "true").lower() in ("1", "true", "yes")


def num_frames(duration_sec: int) -> int:
    return duration_sec * FPS + 1  # 5s->121, 8s->193, 10s->241 (all 4k+1)


def prep_frame(image_bytes: bytes) -> bytes:
    """Any upload -> center-cropped 1248x704 RGB JPEG, the one frame every module uses."""
    img = ImageOps.fit(ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB"), (W, H))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _check(r: requests.Response, what: str) -> dict:
    if not r.ok:
        raise RuntimeError(f"Reactor {what} {r.status_code}: {r.text[:300]}")
    return r.json()


def call_fastpan2_i2v(image_bytes: bytes, prompt_json_str: str, duration_sec: int, seed: int | None = None) -> bytes:
    """Returns MP4 bytes. Raises GuardrailError when Reactor moderation blocks the prompt."""
    if mock_mode():
        return _mock_video(image_bytes, prompt_json_str, duration_sec)

    base = os.getenv("REACTOR_BASE_URL") or "https://api.reactor.inc"
    auth = {"Authorization": f"Bearer {os.environ['REACTOR_API_KEY']}"}

    # 1. upload the start frame
    up = _check(requests.post(f"{base}/files", headers=auth, timeout=60,
                              json={"name": "frame.jpg", "size": len(image_bytes), "mime_type": "image/jpeg"}), "upload")
    requests.put(up["presigned_url"], data=image_bytes, headers={"Content-Type": "image/jpeg"}, timeout=120).raise_for_status()

    # 2. start the job
    # fields confirmed against the API: prompt, seconds (5-20), seed, starting_frame, prompt_mode (rewrite|raw)
    r = requests.post(f"{base}/generations", headers=auth, timeout=60, json={
        "model": "reactor/fast-pan2",
        "input": {"prompt": prompt_json_str, "starting_frame": up["file_id"],
                  "seconds": duration_sec, "prompt_mode": "raw",  # raw: we already send the structured caption
                  **({"seed": seed} if seed is not None else {})},  # same seed for A/B/C = controlled counterfactual
    })
    if r.status_code == 400 and "moderat" in r.text.lower():
        raise GuardrailError(r.text[:300])
    gen = _check(r, "create")

    # 3. poll until done
    deadline = time.monotonic() + 15 * 60
    while gen["status"] in ("queued", "running"):
        if time.monotonic() > deadline:
            raise TimeoutError(f"Reactor generation {gen['id']} still {gen['status']}")
        time.sleep(float(r.headers.get("Retry-After", 5) or 5))
        r = requests.get(f"{base}/generations/{gen['id']}", headers=auth, timeout=30)
        if r.status_code in (429, 503):
            continue
        gen = _check(r, "poll")
    if gen["status"] != "succeeded":
        err = gen.get("error") or {}
        if err.get("code") == "moderated":
            raise GuardrailError(err.get("message", "moderated"))
        raise RuntimeError(f"Reactor generation failed: {err}")

    # 4. download (signed URL, no API key)
    video = next(f for f in gen["files"] if f["name"] == "output.mp4")
    return requests.get(video["url"], timeout=300).content


SOFTEN = {r"\bfirm\b": "smooth", r"\babrupt\b": "gradual", r"\bhazard\b": "vehicle", r"\bincursion\b": "merge",
          r"close-proximity": "controlled", r"\bloss of safe following distance\b": "reduced following gap",
          r"\bevasive\b": "planned", r"\bhard\b": "steady"}


def soften(prompt: str) -> str:
    prompt = sanitize(prompt)
    for pat, rep in SOFTEN.items():
        prompt = re.sub(pat, rep, prompt, flags=re.I)
    return prompt


def generate(image_bytes: bytes, prompt: str, duration_sec: int, seed: int | None = None) -> tuple[bytes, str]:
    """One scenario, with a single softened retry on guardrail block. Returns (mp4, prompt actually used)."""
    try:
        return call_fastpan2_i2v(image_bytes, prompt, duration_sec, seed), prompt
    except GuardrailError as e:
        log.warning("Guardrail blocked prompt, retrying softened: %s", e)
        softer = soften(prompt)
        return call_fastpan2_i2v(image_bytes, softer, duration_sec, seed), softer


def _mock_video(image_bytes: bytes, prompt: str, duration_sec: int) -> bytes:
    """Fake dashcam motion from the still: approach zoom, then brake pitch / lane-shift pan from the events."""
    events = " ".join(json.loads(prompt).get("events", [])).lower()
    starts = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)s\s*[-–]\s*\d+(?:\.\d+)?s:", events)]
    trig = next((t for t in starts if t > 0), 1.0)  # first event after 0s is the maneuver onset
    brake, lat = "brak" in events, (-1 if "to the left" in events else 1 if "to the right" in events else 0)

    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    w, h = 624, 352
    img = cv2.resize(img, (w, h))
    out = Path(tempfile.mkstemp(suffix=".mp4")[1])
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"avc1"), FPS, (w, h))
    zoom = 1.0
    for i in range(num_frames(duration_sec)):
        t = i / FPS
        after = max(0.0, t - trig)
        speed = 0.012 if t < trig or not brake else 0.012 * max(0.0, 1 - after / 1.5)
        zoom += speed / FPS * 4
        dy = 10 * min(after, 0.6) / 0.6 * max(0.0, 1 - max(0, after - 1.5)) if brake and after else 0  # hood pitch, then settle
        dx = lat * 0.18 * w * min(after / 2.0, 1.0)
        M = np.float32([[zoom, 0, (1 - zoom) * w / 2 - dx * zoom], [0, zoom, (1 - zoom) * h / 2 + dy]])
        vw.write(cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT))
    vw.release()
    data = out.read_bytes()
    out.unlink()
    return data


# ---- run cache -------------------------------------------------------------

def save_run(run: dict) -> Path:
    """run = {"telemetry", "summary", "results": [{"key", ..., "video": bytes}]}. Writes cache/runs/<ts>/."""
    d = RUNS / time.strftime("%Y%m%d-%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    meta = {**run, "results": []}
    for r in run["results"]:
        (d / f"{r['key']}.mp4").write_bytes(r["video"])
        meta["results"].append({k: v for k, v in r.items() if k != "video"})
    (d / "run.json").write_text(json.dumps(meta, indent=2))
    return d


def load_run(d: Path) -> dict | None:
    if not (d / "run.json").exists():
        return None
    run = json.loads((d / "run.json").read_text())
    for r in run["results"]:
        r["video"] = (d / f"{r['key']}.mp4").read_bytes()
    return run


def promote(d: Path) -> None:
    shutil.rmtree(DEMO, ignore_errors=True)
    shutil.copytree(d, DEMO)


if __name__ == "__main__":
    assert [num_frames(s) % 4 for s in (5, 8, 10)] == [1, 1, 1]
    assert "smooth braking" in soften("firm braking after the car crashed")
    buf = io.BytesIO()
    Image.new("RGB", (1920, 1080), "gray").save(buf, "PNG")
    frame = prep_frame(buf.getvalue())
    assert Image.open(io.BytesIO(frame)).size == (W, H)
    p = json.dumps({"events": ["0.0s-1.5s: cruising", "1.5s-4.0s: smooth evasive lane shift to the left"]})
    tmp = Path(tempfile.mkstemp(suffix=".mp4")[1])
    tmp.write_bytes(_mock_video(frame, p, 5))
    cap = cv2.VideoCapture(str(tmp))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 121, cap.get(cv2.CAP_PROP_FRAME_COUNT)
    tmp.unlink()
    print("ok")
