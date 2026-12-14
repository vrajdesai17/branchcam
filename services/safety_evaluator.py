"""Module C: sample frames from all 3 clips, one comparative VLM call ranks the futures."""
import logging
import re
import tempfile
from pathlib import Path

import cv2

from services.llm import vlm_json

N_FRAMES = 5  # x3 clips = 15 images in the comparative call
TIERS = ("HIGH_RISK", "CLOSE_CALL", "SAFE")


def verdict(score: int) -> str:
    """Rubric is enforced in code so the badge can never disagree with the score."""
    return "SAFE" if score >= 70 else "CLOSE_CALL" if score >= 40 else "HIGH_RISK"


def sample_frames(mp4: bytes, n: int = N_FRAMES) -> list[tuple[float, bytes]]:
    """n evenly spaced (timestamp_sec, JPEG) pairs, downscaled to keep 3x8 images cheap."""
    tmp = Path(tempfile.mkstemp(suffix=".mp4")[1])
    tmp.write_bytes(mp4)
    cap = cv2.VideoCapture(str(tmp))
    try:
        total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 24
        if total <= 0:
            return []
        out = []
        for i in range(n):
            idx = round(i * (total - 1) / (n - 1)) if total > 1 else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, img = cap.read()
            if ok:
                img = cv2.resize(img, (480, round(480 * img.shape[0] / img.shape[1])))
                out.append((round(idx / fps, 2), cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()))
        return out
    finally:
        cap.release()
        tmp.unlink(missing_ok=True)


PROMPT = """You are a fleet-safety forensic analyst comparing {k} simulated dashcam futures of the SAME moment.
All clips start from the identical frame; only the driver's reaction differs. Speed {speed} mph, road "{road}", clip {duration}s.

The images are in order:
{index}

Scenarios:
{scenarios}

Compare the futures DIRECTLY against each other using the visible clearance to other road users
(gap to the vehicle ahead, lateral space during lane changes, how close the closest approach gets).

Strict rubric for safety_score:
- 70-100 SAFE: clear stopping margin, or smooth controlled lane clearance.
- 40-69 CLOSE_CALL: tight margin, late deceleration, or abrupt maneuver.
- 0-39 HIGH_RISK: severe closing distance, unsafe lane incursion, or near-contact.
Scores MUST differ between scenarios and reflect the actual visual clearance; do not give similar scores
unless the frames are genuinely indistinguishable.

critical_timestamp_sec: the moment of closest approach or peak maneuver, in seconds. It must be >= 0.5.

summary: driver coaching, max 2 short sentences, max 35 words total. Plain language, actionable.

Return JSON: {{"scenarios": [{{"key": "A", "safety_score": 0-100, "critical_timestamp_sec": 2.4, "summary": "..."}}, ...]}}"""


def two_sentences(text: str, max_words: int = 35) -> str:
    sents = re.split(r"(?<=[.!?])\s+", str(text).strip())
    words = " ".join(sents[:2]).split()
    return " ".join(words[:max_words]) + ("…" if len(words) > max_words else "")


def heuristic(s: dict, tel: dict) -> dict:
    """No-VLM fallback so mock demos still show badges. Earlier + braking + dry = safer."""
    score = 100 - s["trigger"] * 14 - (tel["speed"] - 15) * 0.4
    score -= {"Wet / Rainy": 12, "Night / Low Visibility": 8}.get(tel["road"], 0)
    score += {"Hard Brake": 8, "Swerve Left + Brake": 10, "Swerve Right + Brake": 10, "Maintain Speed / Hold Lane": -30}.get(s["action"], 0)
    score = int(max(5, min(98, score)))
    return {"verdict": verdict(score), "safety_score": score, "critical_timestamp_sec": round(s["trigger"] + 1.2, 1),
            "summary": f"(Heuristic, no VLM.) Reacting at {s['trigger']:.1f}s scores {score}/100. "
                       f"Earlier, decisive inputs keep the widest margin."}


def clean(raw: dict, s: dict, tel: dict) -> dict:
    score = max(0, min(100, int(float(raw.get("safety_score", 50)))))
    t = float(raw.get("critical_timestamp_sec") or 0)
    if t < 0.5:  # the model sometimes answers 0.0; the trigger is the earliest meaningful moment
        t = max(0.5, s["trigger"])
    return {"verdict": verdict(score), "safety_score": score, "critical_timestamp_sec": round(min(t, tel["duration"]), 1),
            "summary": two_sentences(raw.get("summary", ""))}


SCHEMA = {"type": "object", "additionalProperties": False, "required": ["scenarios"], "properties": {
    "scenarios": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["key", "safety_score", "critical_timestamp_sec", "summary"],
        "properties": {"key": {"type": "string"}, "safety_score": {"type": "integer"},
                       "critical_timestamp_sec": {"type": "number"}, "summary": {"type": "string"}}}}}}


def evaluate_all(clips: list[tuple[dict, bytes]], tel: dict, describe) -> dict[str, dict]:
    """clips: [(scenario, mp4)]. One VLM call for all of them. Returns {key: eval}."""
    images, index = [], []
    for s, mp4 in clips:
        frames = sample_frames(mp4)
        start = len(images) + 1
        images += [jpg for _, jpg in frames]
        stamps = ", ".join(f"#{start + i}={t:.1f}s" for i, (t, _) in enumerate(frames))
        index.append(f"Scenario {s['key']}: images {stamps}")
    listing = "\n".join(f"{s['key']}: {describe(s)}" for s, _ in clips)
    try:
        out = vlm_json(PROMPT.format(k=len(clips), index="\n".join(index), scenarios=listing, **tel), images, SCHEMA)
    except Exception:
        logging.exception("comparative evaluation failed; using heuristic")  # full traceback + raw text
        out = None
    got = parse_scenarios(out)
    if out is not None and len(got) < len(clips):
        logging.error("comparative evaluation returned unusable JSON; using heuristic for missing keys: %s", out)
    return {s["key"]: clean(got[s["key"]], s, tel) if s["key"] in got else heuristic(s, tel) for s, _ in clips}


def parse_scenarios(out) -> dict[str, dict]:
    """Accept {"scenarios": [...]}, any other list value, or {"A": {...}}; keys like "Scenario A" -> "A"."""
    if not isinstance(out, dict):
        return {}
    items = out.get("scenarios") or next((v for v in out.values() if isinstance(v, list)), None)
    if items is None:
        items = [{**v, "key": k} for k, v in out.items() if isinstance(v, dict)]
    got = {}
    for r in items:
        if not isinstance(r, dict):
            continue
        m = re.search(r"\b([A-Z])\s*$", str(r.get("key") or r.get("scenario") or "").strip().upper())
        if m:
            got[m.group(1)] = r
    return got


def best_key(results: list[dict]) -> tuple[str | None, bool]:
    """Highest score; ties go to the higher verdict tier, then the earlier reaction. Returns (key, was_tie)."""
    ok = [r for r in results if r.get("eval")]
    if not ok:
        return None, False
    rank = lambda r: (r["eval"]["safety_score"], TIERS.index(r["eval"]["verdict"]), -r["trigger"])  # noqa: E731
    ok.sort(key=rank, reverse=True)
    tie = len(ok) > 1 and ok[0]["eval"]["safety_score"] == ok[1]["eval"]["safety_score"]
    return ok[0]["key"], tie


if __name__ == "__main__":
    tel = {"speed": 45, "road": "Wet / Rainy", "duration": 8}
    a = heuristic({"action": "Hard Brake", "trigger": 1.0}, tel)
    b = heuristic({"action": "Hard Brake", "trigger": 3.0}, tel)
    assert a["safety_score"] > b["safety_score"]
    assert [verdict(x) for x in (70, 69, 40, 39)] == ["SAFE", "CLOSE_CALL", "CLOSE_CALL", "HIGH_RISK"]
    c = clean({"safety_score": "55", "critical_timestamp_sec": 0.0, "summary": "One. Two. Three."}, {"trigger": 1.5}, tel)
    assert c["critical_timestamp_sec"] == 1.5 and c["summary"] == "One. Two." and c["verdict"] == "CLOSE_CALL"
    assert len(two_sentences("word " * 60 + ".").split()) == 35
    tie = [{"key": "A", "trigger": 3.0, "eval": {"safety_score": 60, "verdict": "CLOSE_CALL"}},
           {"key": "B", "trigger": 1.0, "eval": {"safety_score": 60, "verdict": "CLOSE_CALL"}}]
    assert best_key(tie) == ("B", True)
    assert sample_frames(b"not a video") == []
    assert set(parse_scenarios({"scenarios": [{"key": "Scenario A"}, {"key": "b"}]})) == {"A", "B"}
    assert set(parse_scenarios({"evaluations": [{"scenario": "C"}]})) == {"C"}
    assert set(parse_scenarios({"A": {"safety_score": 5}})) == {"A"} and parse_scenarios(None) == {}
    print("ok")
