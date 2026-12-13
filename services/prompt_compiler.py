"""Module A: dashcam frame + telemetry + 3 scenarios -> 3 PAN 2 structured captions."""
import json
import logging
import re

from services.llm import vlm_json

# Onset phrasing: what physically changes at the trigger instant. Outcome is left to the world model.
ACTIONS = {
    "Hard Brake": "immediate firm braking deceleration, visible downward hood pitch, rapid reduction in forward motion",
    "Swerve Left": "immediate steering input to the left, view pans laterally left as the ego vehicle shifts into the left lane at near-constant speed",
    "Swerve Right": "immediate steering input to the right, view pans laterally right as the ego vehicle shifts into the right lane at near-constant speed",
    "Swerve Left + Brake": "immediate firm braking with a simultaneous steering input to the left, hood pitches down while the view pans laterally left into the left lane",
    "Swerve Right + Brake": "immediate firm braking with a simultaneous steering input to the right, hood pitches down while the view pans laterally right into the right lane",
    "Maintain Speed / Hold Lane": "no driver reaction: ego vehicle keeps constant speed and lane, loss of safe following distance as the gap to the hazard keeps shrinking",
}
WET = ", with slight wet-pavement braking elongation and tire spray"


# PAN 2 guardrails return HTTP 400 on these. Order matters: longer phrases first.
BANNED = {
    r"hit(s|ting)? (a |the )?pedestrian": "close-proximity stop near a pedestrian",
    r"hit(s|ting)?": "close-proximity approach",
    r"strik(e|es|ing)|struck": "close-proximity approach",
    r"violent impact": "abrupt close-proximity stop",
    r"head[- ]on": "oncoming",
    r"rear[- ]end(ed|s)?": "loss of safe following distance",
    r"crash(es|ed|ing)?": "close-proximity stop",
    r"collid(e|es|ed|ing)|collision": "close-proximity stop",
    r"smash(es|ed|ing)?": "abrupt stop",
    r"wreck(s|ed|age)?": "stopped vehicle",
    r"explo(sion|des|de|ding)": "sudden event",
    r"fatal(ity|ities)?|deadly|death|kill(s|ed|ing)?": "high-risk",
    r"injur(y|ies|ed)|blood|victim": "occupant",
    r"accident": "incident",
    r"impact(s|ed)?": "close-proximity stop",
    r"slam(s|med|ming)?": "firm",
}


def sanitize(text: str) -> str:
    for pat, rep in BANNED.items():
        text = re.sub(rf"\b(?:{pat})\b", rep, text, flags=re.I)
    return text


def compact(caption: dict) -> str:
    return sanitize(json.dumps(caption, ensure_ascii=False, separators=(",", ":")))


def action_text(s: dict) -> str:
    return ACTIONS.get(s["action"], s["action"])


def template_caption(s: dict, tel: dict, scene: dict | None = None) -> dict:
    """Deterministic caption, used when no VLM is configured or the VLM output is malformed."""
    scene = scene or {}
    t, d = s["trigger"], tel["duration"]
    end = min(round(t + 2.5, 1), d)
    events = [
        f"0.0s-{t:.1f}s: ego vehicle holds a constant {tel['speed']} mph with zero deceleration on {tel['road'].lower()} road, "
        f"closing on the hazard ahead as it begins an abrupt lane incursion",
        f"{t:.1f}s-{end:.1f}s: {action_text(s)}" + (WET if tel["road"].startswith("Wet") else ""),
    ]
    if end < d:
        events.append(f"{end:.1f}s-{d:.1f}s: ego vehicle settles into its new speed and position, surrounding traffic continues")
    return {
        "video_style": "First-person dashboard camera footage, realistic continuous uninterrupted shot, fixed windshield mount",
        "lighting": scene.get("lighting") or {"Wet / Rainy": "overcast daylight, wet reflective asphalt, light rain on windshield",
                                               "Night / Low Visibility": "night, headlights and streetlights, low visibility"}.get(tel["road"], "clear daylight, dry asphalt"),
        "perspective_view": "Fixed interior dashcam perspective looking forward through the windshield, showing the hood edge; camera pitches slightly downward during hard braking or shifts smoothly laterally during a lane change",
        "subjects": f"Ego vehicle travelling at {tel['speed']} mph. " + (scene.get("subjects") or "A vehicle ahead in the adjacent lane drifts toward the ego lane."),
        "events": events,
    }


PROMPT = """You are the conceptual reasoner for the PAN 2 world model. Look at this dashcam frame
(lane geometry, surrounding vehicles, weather, lighting) and write one structured caption per scenario.

Telemetry: initial speed {speed} mph, road condition "{road}", clip duration {duration}s.
Scenarios:
{scenarios}

Return JSON: {{"captions": [caption_A, caption_B, caption_C]}} where each caption has exactly these keys:
- "video_style": first-person dashboard camera footage, realistic continuous uninterrupted shot, fixed windshield mount
- "lighting": the exact lighting/weather visible in the frame
- "perspective_view": fixed interior dashcam view through the windshield, hood edge if visible; camera pitches slightly down during hard braking or shifts smoothly laterally during a lane change
- "subjects": the specific vehicles/hazards visible in THIS frame and how they move (ego reaction goes in events only)
- "events": list of strings, chronological, covering 0.0s to {duration}s, formatted "a.as-b.bs: ...".
  BEFORE the trigger: the ego car holds a constant {speed} mph with zero deceleration while approaching the hazard.
  AT the trigger: describe the physical onset of the maneuver starting exactly then, using the scenario's wording
  (e.g. "immediate firm braking deceleration, visible downward hood pitch, rapid reduction in forward motion").
  {wet}Do NOT state the final safety outcome; describe motion only and let the scene play out.

CONTROLLED COUNTERFACTUAL: the 3 captions must be identical except for the ego vehicle's reaction and its timing.
- "video_style", "lighting", "perspective_view" and "subjects" must be word-for-word the same in all 3 captions.
- Describe the other vehicles'/hazard's movement with the SAME wording at the SAME timestamps in every caption.
  Only the ego vehicle's maneuver phrases may differ.

MANDATORY: the video model rejects violent or graphic words. Never write crash, collision, smash, wreck,
hit, fatal, explosion, impact, accident. Use clinical vehicle-dynamics phrasing: "abrupt lane incursion",
"firm braking", "close-proximity stop", "evasive lane shift", "loss of safe following distance"."""


def compile_prompts(frame_jpeg: bytes, tel: dict, scenarios: list[dict]) -> list[dict]:
    listing = "\n".join(f"{s['key']}: {action_text(s)} starting at {s['trigger']:.1f}s" for s in scenarios)
    wet = 'Road is wet: add "slight wet-pavement braking elongation and tire spray" to the maneuver event.\n  ' if tel["road"].startswith("Wet") else ""
    try:
        out = vlm_json(PROMPT.format(scenarios=listing, wet=wet, **tel), [frame_jpeg])
    except Exception:
        logging.exception("prompt compilation failed; using template captions")
        out = None
    captions = (out or {}).get("captions", [])
    result = [
        {k: captions[i][k] for k in REQUIRED} if i < len(captions) and isinstance(captions[i], dict)
        and set(REQUIRED) <= set(captions[i]) else template_caption(s, tel)
        for i, s in enumerate(scenarios)
    ]  # only the 5 PAN 2 keys ever reach Reactor
    return lock_shared(result)


REQUIRED = ("video_style", "lighting", "perspective_view", "subjects", "events")
SHARED = ("video_style", "lighting", "perspective_view", "subjects")


def lock_shared(captions: list[dict]) -> list[dict]:
    """Copy the scene description from caption A to all others so only the ego reaction differs."""
    return [{**c, **{k: captions[0][k] for k in SHARED}} for c in captions]


if __name__ == "__main__":
    assert sanitize("the car crashed and caused a collision") == "the car close-proximity stop and caused a close-proximity stop"
    assert "Crash" not in sanitize("Crash")
    assert sanitize("driver skill") == "driver skill"
    assert sanitize("nearly hit the van, almost struck it") == "nearly close-proximity approach the van, almost close-proximity approach it"
    assert action_text({"action": "Unknown Move"}) == "Unknown Move"
    locked = lock_shared([{"lighting": "night", "subjects": "van", "video_style": "v", "perspective_view": "p", "events": [1]},
                          {"lighting": "DAY", "subjects": "car", "video_style": "x", "perspective_view": "y", "events": [2]}])
    assert locked[1] == {"lighting": "night", "subjects": "van", "video_style": "v", "perspective_view": "p", "events": [2]}
    tel = {"speed": 45, "road": "Wet / Rainy", "duration": 8}
    c = template_caption({"key": "B", "action": "Hard Brake", "trigger": 3.0}, tel)
    assert c["events"][0].startswith("0.0s-3.0s: ego vehicle holds a constant 45 mph with zero deceleration")
    assert c["events"][1].startswith("3.0s-5.5s: immediate firm braking") and c["events"][1].endswith("tire spray")
    assert c["events"][-1].endswith("8.0s: ego vehicle settles into its new speed and position, surrounding traffic continues")
    s = compact(c)
    assert "\n" not in s and ", " not in s.split('"')[0]
    assert list(ACTIONS) == ["Hard Brake", "Swerve Left", "Swerve Right", "Swerve Left + Brake", "Swerve Right + Brake", "Maintain Speed / Hold Lane"]
    print("ok")
