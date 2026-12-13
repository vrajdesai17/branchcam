"""One VLM call, three providers. Returns parsed JSON or None when no provider is configured."""
import base64
import json
import os
import re

DEFAULT_MODELS = {"openai": "gpt-4o", "anthropic": "claude-sonnet-5-5", "gemini": "gemini-2.5-flash"}
TIMEOUT = 90  # seconds; the 15-image comparative call takes ~20s
NATIVE_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}


def provider() -> str | None:
    p = os.getenv("LLM_PROVIDER", "").lower().strip()
    if p in DEFAULT_MODELS:
        return p
    return next((name for name, key in NATIVE_KEYS.items() if os.getenv(key)), None)


def _key(p: str) -> str | None:
    return os.getenv("LLM_API_KEY") or os.getenv(NATIVE_KEYS[p])


def _parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)  # tolerate ```json fences / chatter
    return json.loads(m.group(0) if m else text)


def vlm_json(prompt: str, images: list[bytes]) -> dict | None:
    """images: JPEG bytes. Returns the model's JSON object, or None if no LLM is configured."""
    p = provider()
    if not p:
        return None
    model = os.getenv("LLM_MODEL") or DEFAULT_MODELS[p]
    b64 = [base64.standard_b64encode(i).decode() for i in images]

    if p == "openai":
        from openai import OpenAI
        content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in b64]
        r = OpenAI(api_key=_key(p), timeout=TIMEOUT).chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": content + [{"type": "text", "text": prompt}]}],
        )
        return _parse(r.choices[0].message.content)

    if p == "anthropic":
        import anthropic
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}} for b in b64]
        r = anthropic.Anthropic(api_key=_key(p), timeout=TIMEOUT).messages.create(
            model=model,
            max_tokens=16000,
            messages=[{"role": "user", "content": content + [{"type": "text", "text": prompt + "\n\nReply with only the JSON object."}]}],
        )
        if r.stop_reason == "refusal":
            raise RuntimeError("VLM declined the request")
        return _parse("".join(b.text for b in r.content if b.type == "text"))

    from google import genai
    from google.genai import types
    parts = [types.Part.from_bytes(data=i, mime_type="image/jpeg") for i in images]
    r = genai.Client(api_key=_key(p)).models.generate_content(
        model=model,
        contents=parts + [prompt],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return _parse(r.text)
