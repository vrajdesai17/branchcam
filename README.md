# Counterfactual Dashcam

Fleet-safety "what-if" simulator. One dashcam frame → 3 alternate driver reactions → 3 parallel futures generated with IFM's **FastPAN2** world model (via Reactor), scored side by side by a vision-language model with a coaching note for each.

## Run
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # add your VLM key + REACTOR_API_KEY; MOCK_MODE=true runs free
.venv/bin/uvicorn server:app --port 8000
```
Open http://localhost:8000 — or http://localhost:8000/#demo to load the saved demo run instantly.

## How it works
- `services/prompt_compiler.py`: the VLM reads the frame and writes 3 PAN 2 structured captions, tying each reaction to its trigger time (with a guardrail-safe word filter)
- `services/reactor_client.py`: FastPAN2 image-to-video (`reactor/fast-pan2`): upload, generate, poll, download, with one softened retry on a moderation block; also mock mode and the run cache
- `services/safety_evaluator.py`: 8 frames per clip, one comparative VLM call that scores all 3 futures against a strict rubric
- `server.py` + `static/index.html`: FastAPI streams results to a single-page UI with a synced 3-video player and a printable coaching brief
