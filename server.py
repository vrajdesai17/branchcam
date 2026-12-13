"""Web UI backend: FastAPI + one static page. Run: uvicorn server:app --port 8000"""
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from fastapi import FastAPI, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from services import llm  # noqa: E402
from services.prompt_compiler import ACTIONS, action_text, compact, compile_prompts  # noqa: E402
from services.reactor_client import DEMO, RUNS, generate, mock_mode, prep_frame, promote  # noqa: E402
from services.safety_evaluator import best_key, evaluate_all  # noqa: E402

logging.basicConfig(level=logging.INFO)
ROOT = Path(__file__).parent
PRESETS = ROOT / "assets" / "presets"
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

app = FastAPI()
app.mount("/presets", StaticFiles(directory=PRESETS), name="presets")
app.mount("/cache", StaticFiles(directory=CACHE), name="cache")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/config")
def config():
    presets = sorted(p.name for p in PRESETS.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return {"presets": presets, "actions": list(ACTIONS), "mock": mock_mode(),
            "vlm": llm.provider(), "has_demo": (DEMO / "run.json").exists()}


def title(s: dict) -> str:
    return f"{s['action']} at {s['trigger']:.1f}s"


def url(p: Path) -> str:
    return "/cache/" + p.relative_to(CACHE).as_posix()


@app.post("/api/simulate")
async def simulate(config: str = Form(...), preset: str = Form(""), image: UploadFile | None = None):
    cfg = json.loads(config)
    tel, scenarios = cfg["telemetry"], cfg["scenarios"]
    if any(s.get("action") not in ACTIONS for s in scenarios):
        raise HTTPException(400, "Unknown action; choose one of: " + ", ".join(ACTIONS))
    if image is not None:
        raw = await image.read()
    elif preset and (PRESETS / Path(preset).name).is_file():
        raw = (PRESETS / Path(preset).name).read_bytes()
    else:
        raise HTTPException(400, "No image")
    try:
        frame = prep_frame(raw)
    except Exception:
        raise HTTPException(400, "Couldn't read that image. Please use a JPG or PNG (iPhone HEIC photos need converting).")

    def stream():  # NDJSON: one event per line so the page can fill in as clips finish
        d = RUNS / time.strftime("%Y%m%d-%H%M%S")
        d.mkdir(parents=True, exist_ok=True)
        (d / "frame.jpg").write_bytes(frame)
        seed = random.randint(0, 999_999)  # one seed for all 3 futures: only the driver's reaction differs
        yield json.dumps({"event": "seed", "seed": seed}) + "\n"
        yield json.dumps({"event": "stage", "text": "Reading the scene and compiling PAN 2 prompts"}) + "\n"
        captions = compile_prompts(frame, tel, scenarios)
        yield json.dumps({"event": "stage", "text": "Generating 3 futures with FastPAN2"}) + "\n"

        def one(i: int) -> dict:
            s = scenarios[i]
            out = {**s, "title": title(s), "prompt": compact(captions[i])}
            try:
                video, used = generate(frame, out["prompt"], tel["duration"], seed)
                (d / f"{s['key']}.mp4").write_bytes(video)
                out.update(softened=used != out["prompt"], prompt=used, video=url(d / f"{s['key']}.mp4"))
                clips[s["key"]] = video
            except Exception as e:  # one bad scenario must not sink the other two on stage
                logging.exception("scenario %s failed", s["key"])
                out["error"] = f"{type(e).__name__}: {e}"
            return out

        results, clips = [], {}
        with ThreadPoolExecutor(max_workers=3) as ex:
            for f in as_completed([ex.submit(one, i) for i in range(len(scenarios))]):
                results.append(f.result())
                yield json.dumps({"event": "result", "result": results[-1]}) + "\n"

        results.sort(key=lambda r: r["key"])
        if clips:
            yield json.dumps({"event": "stage", "text": "Evaluating safety across all 3 futures"}) + "\n"
            evals = evaluate_all([(r, clips[r["key"]]) for r in results if r["key"] in clips], tel,
                                 lambda s: f"{action_text(s)} starting at {s['trigger']:.1f}s")
            for r in results:
                if r["key"] in evals:
                    r["eval"] = evals[r["key"]]
        best, tie = best_key(results)
        summary = ""
        if best:
            b = next(r for r in results if r["key"] == best)
            summary = (f"Scenario {best} ({b['title']}) kept the widest safety margin on {tel['road'].lower()} "
                       f"at {tel['speed']} mph — {b['eval']['safety_score']}/100"
                       + (" (tied; earlier reaction wins)." if tie else "."))
        run = {"telemetry": tel, "summary": summary, "best": best, "seed": seed, "frame": url(d / "frame.jpg"),
               "run_id": d.name, "results": results}
        (d / "run.json").write_text(json.dumps(run, indent=2))
        yield json.dumps({"event": "done", "run": run}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.get("/api/demo")
def demo():
    if not (DEMO / "run.json").exists():
        raise HTTPException(404, "No demo run saved yet")
    run = json.loads((DEMO / "run.json").read_text())
    # saved URLs point at cache/runs/<id>/…; the copy lives in cache/demo_run/
    run["frame"] = url(DEMO / "frame.jpg") if (DEMO / "frame.jpg").exists() else None
    for r in run["results"]:
        if (DEMO / f"{r['key']}.mp4").exists():
            r["video"] = url(DEMO / f"{r['key']}.mp4")
    run.pop("run_id", None)  # already promoted
    return run


@app.post("/api/promote/{run_id}")
def promote_run(run_id: str):
    d = RUNS / Path(run_id).name
    if not (d / "run.json").exists():
        raise HTTPException(404, "Unknown run")
    promote(d)
    return {"ok": True}
