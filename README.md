# Counterfactual Dashcam

**A fleet-safety "what-if" simulator built on IFM's PAN 2 world model.**

When a commercial driver has a near-miss, safety managers usually get one thing: the dashcam replay of what happened. That shows the mistake, but not what the driver *should* have done. Counterfactual Dashcam takes **one dashcam frame from just before a hazard** and generates **three parallel futures**, one for each alternative driver reaction. It plays them side by side, perfectly in sync, and has a vision-language model score each outcome and write a short coaching note.

> *"What if the driver had braked two seconds earlier? What if they'd swerved instead?"* Now you can watch it.

---

## What it does

1. **Pick a starting frame.** Choose one of the built-in scenes (highway cut-off, rainy intersection, city lane merge) or upload your own dashcam still. Drag and drop works anywhere on the page.
2. **Set the context.** Choose speed (15–75 mph), road condition (dry, wet or night) and clip length (5, 8 or 10 s). Presets fill these in to match their scene, and uploaded photos are checked for night lighting automatically.
3. **Configure 3 reactions.** Each scenario gets a maneuver and a reaction time (0.5–5.0 s):
   - Hard Brake
   - Swerve Left
   - Swerve Right
   - Swerve Left + Brake
   - Swerve Right + Brake
   - Maintain Speed / Hold Lane
4. **Simulate 3 Futures.** All three videos are generated in parallel with **FastPAN2** and appear as each finishes.
5. **Review the results:**
   - **Recommended action** banner showing which reaction kept the widest margin
   - **Synchronized player:** one play/scrub control drives all three videos, and a shared timeline marks each reaction point and critical moment
   - **Per-scenario card:** verdict badge (SAFE / CLOSE CALL / HIGH RISK), safety score (0–100), critical moment, and a 2-sentence driver coaching note
   - **Export Coaching Brief:** a clean, printable 1-page report
   - **Prompt inspector:** the exact PAN 2 caption sent for each video

## Real-world use cases

**Fleet driver coaching.** After a harsh-braking or near-miss event, a safety manager drops in the frame from just before it and shows the driver what an earlier brake or a different maneuver would have looked like. Coaching shifts from "you did it wrong" to "here's what better looks like", using the driver's own road and moment.

**New-driver onboarding and training.** Turn real (anonymized) incidents from your fleet into training modules. Trainees predict the safest reaction, then watch all three futures play out. That's more memorable than slides or generic videos.

**Incident review and post-incident debriefs.** Give review boards a visual starting point for "was this avoidable, and how?" Side-by-side futures help focus the discussion on reaction time and maneuver choice.

**Insurance and risk teams.** Show how reaction time changes outcomes in specific, common scenarios (cut-offs, intersection crossings, pedestrians at night) to support safety programs, premium discussions, or driver-scorecard design.

**Safety policy and SOP design.** Test rules of thumb before rolling them out: is "brake in a straight line, don't swerve" the right default for urban routes? Compare the options on your own fleet's typical scenes.

**Telematics and dashcam platforms.** Add a "what-if" view to existing event-review tools. Every flagged event becomes a coaching opportunity, not just a clip in an archive.

**Rideshare, delivery and school transport.** Train high-mileage or high-responsibility drivers on the scenarios they meet most: cyclists, double-parked vans, children near crosswalks, night pedestrians.

**Driving schools and road-safety campaigns.** Show learners and the public, in a few seconds of video, why following distance and early braking matter.

**Simulation and autonomous-driving teams (exploratory).** Quickly sketch alternative trajectories from a single real frame to brainstorm edge cases, before investing in full simulation setups.

> These are coaching and decision-support uses. The videos come from a generative world model, so they illustrate plausible outcomes; they are not evidence for crash reconstruction or liability decisions (see [Limitations](#limitations)).

## A controlled counterfactual

A fair comparison should change *only* the driver's reaction. Three things make sure of that:

- **Same starting frame.** All three futures begin from the identical image.
- **Same random seed.** One seed is picked per run and shared by all three generations (shown in the UI as `Seed 482910 · locked A/B/C`).
- **Same scene wording.** Lighting, camera, scene description and the other road users' movement are identical across the three prompts. This is enforced in code, not just requested from the model. Only the ego vehicle's maneuver and its timing differ.

## How it works

```
 dashcam frame + telemetry + 3 reactions
                │
                ▼
 ┌──────────────────────────────┐
 │ 1. Prompt compiler (VLM)     │  reads the scene, writes 3 PAN 2 structured captions
 └──────────────────────────────┘
                │  3 compact JSON captions
                ▼
 ┌──────────────────────────────┐
 │ 2. FastPAN2 via Reactor      │  3 image-to-video jobs in parallel, shared seed
 └──────────────────────────────┘
                │  3 MP4s (1248×704, 24 fps), streamed to the UI as each finishes
                ▼
 ┌──────────────────────────────┐
 │ 3. Comparative safety judge  │  one VLM call compares all 3 futures side by side
 └──────────────────────────────┘
                │
                ▼
   scores · verdicts · coaching · recommendation
```

### 1. Prompt compiler (`services/prompt_compiler.py`)
PAN 2 works best with a **structured caption**, not plain text. A VLM looks at the frame and writes one caption per scenario with five keys: `video_style`, `lighting`, `perspective_view`, `subjects` and `events`. The `events` list is a timeline:

- **Before the trigger:** the car holds a constant speed with zero deceleration while the hazard develops.
- **At the trigger:** the physical onset of the maneuver, e.g. *"immediate firm braking deceleration, visible downward hood pitch, rapid reduction in forward motion"*.
- **Wet roads** add braking elongation and tire spray.
- **The outcome is never written into the prompt.** The world model decides what happens.

PAN 2 runs content moderation, so a word filter rewrites violent or graphic terms into clinical driving language ("crash" becomes "close-proximity stop"). Only the five PAN 2 keys are ever sent. If the VLM fails, a deterministic template caption is used instead.

### 2. FastPAN2 client (`services/reactor_client.py`)
Uses Reactor's generation API with the `reactor/fast-pan2` model:

1. Upload the frame (`POST /files`).
2. Start the job (`POST /generations`) with `prompt_mode: "raw"` (we send our own caption), the frame, the clip length and the shared seed.
3. Poll until it finishes, then download `output.mp4`.

If moderation blocks a prompt, it retries once with softer wording. A **mock mode** synthesizes pan/zoom clips locally so the whole app can be developed and tested without spending credits.

### 3. Comparative safety judge (`services/safety_evaluator.py`)
Five time-stamped frames are sampled from each clip, and all 15 are sent to the VLM in **one call**, so it compares the futures directly instead of judging each in isolation. The VLM is asked to:

- score against a strict rubric:

  | Score  | Verdict    | Meaning                                                      |
  |--------|------------|--------------------------------------------------------------|
  | 70–100 | SAFE       | Clear stopping margin or smooth, controlled lane clearance   |
  | 40–69  | CLOSE CALL | Tight margin, late deceleration, or abrupt maneuver          |
  | 0–39   | HIGH RISK  | Severe closing distance, unsafe lane incursion, near-contact |

- report the critical moment (the closest approach, never before 0.5 s);
- write a coaching note of at most 2 sentences and about 35 words.

The verdict is derived from the score in code, so the badge always matches the rubric. Ties go to the earlier reaction.

### 4. Web app (`server.py`, `static/index.html`)
A FastAPI backend streams progress as newline-delimited JSON. The frontend is a single HTML file with no build step: plain HTML, CSS and JavaScript, with a drift-corrected synchronized player and print styles for the coaching brief.

## Getting started

**Requirements:** Python 3.10+, a [Reactor](https://reactor.inc) API key with FastPAN2 access, and an API key for one VLM provider (Anthropic, OpenAI or Google Gemini).

```bash
git clone https://github.com/vrajdesai17/counterfactual-dashcam.git
cd counterfactual-dashcam
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env      # then fill in your keys
.venv/bin/uvicorn server:app --port 8000
```

Open **http://localhost:8000**.

### Configuration (`.env`)

| Variable           | Purpose                                                                                                  |
|--------------------|----------------------------------------------------------------------------------------------------------|
| `LLM_PROVIDER`     | `anthropic`, `openai` or `gemini` (auto-detected from the provider's own key variable if blank)          |
| `LLM_API_KEY`      | Key for that provider                                                                                    |
| `LLM_MODEL`        | Optional override (defaults: `claude-sonnet-5-5`, `gpt-4o`, `gemini-2.5-flash`)                          |
| `REACTOR_API_KEY`  | Reactor API key                                                                                          |
| `REACTOR_BASE_URL` | `https://api.reactor.inc`                                                                                |
| `MOCK_MODE`        | `true` = generate clips locally for free; `false` = real FastPAN2 videos                                 |

With no VLM key set, the app still runs and uses a simple labelled heuristic for scores.

### Live-demo safety net
Click **⭐ Save as demo run** on a good result to store it in `cache/demo_run/`. Then turn on **Demo cache** in the header, or open **http://localhost:8000/#demo**, to load it instantly with no network needed.

## Project structure

```
counterfactual-dashcam/
├── server.py                  # FastAPI app: presets, simulate (streaming), demo cache
├── static/index.html          # the entire UI
├── services/
│   ├── llm.py                 # one VLM call, three providers
│   ├── prompt_compiler.py     # frame -> 3 PAN 2 captions, word filter, shared-scene lock
│   ├── reactor_client.py      # FastPAN2 upload / generate / poll, mock mode, run cache
│   └── safety_evaluator.py    # frame sampling, comparative scoring, tie-break
├── assets/presets/            # built-in dashcam frames
└── cache/
    ├── runs/                  # every run's videos + results (git-ignored)
    └── demo_run/              # the saved demo run
```

## API

| Method | Path                    | Description                                                                         |
|--------|-------------------------|-------------------------------------------------------------------------------------|
| `GET`  | `/api/config`           | Presets, available actions, mock/VLM status                                         |
| `POST` | `/api/simulate`         | Multipart: `config` (JSON) + `preset` or `image`. Streams `seed`, `stage`, `result` and `done` events |
| `GET`  | `/api/demo`             | The saved demo run                                                                  |
| `POST` | `/api/promote/{run_id}` | Save a run as the demo run                                                          |

## Limitations

- **It's a generative world model, not a physics simulator.** FastPAN2 produces plausible video, not guaranteed physics. Locking the seed and the scene wording keeps the comparison fair, but an individual clip can still do something unexpected. Treat results as a coaching aid, not crash reconstruction.
- **Some settings show up more clearly than others.** The type of maneuver (brake vs. swerve) is clearly visible, and reaction timing is followed approximately. Exact speed is mostly conveyed through the prompt rather than precisely rendered.
- **The start frame sets the look.** A daytime photo stays daytime. Use a real night or rain frame for those conditions.
- **Scores come from a VLM.** It judges what is visible in five frames per clip, which is good for relative ranking but not a measured distance.

## Tech stack

Python · FastAPI · Uvicorn · OpenCV · Pillow · Reactor API (FastPAN2 / PAN 2) · Anthropic / OpenAI / Google GenAI SDKs · vanilla HTML/CSS/JS
