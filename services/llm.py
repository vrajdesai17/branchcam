"""One VLM call, three providers. Returns parsed JSON or None when no provider is configured."""
import base64
import json
import logging
import os
import re
import time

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
    """Strip ```json fences and prose; decode the first complete {...} block. Errors carry the raw text."""
    t = re.sub(r"```(?:json)?", "", text or "")
    try:
        i = t.find("{")
        return json.JSONDecoder().raw_decode(t, i)[0] if i >= 0 else json.loads(t)
    except ValueError as e:
        raise ValueError(f"{e}; raw response: {text!r}") from e


def _transient(e: Exception) -> bool:
    """Timeouts, 429 rate limits and 529 overloaded (any provider SDK)."""
    status = getattr(e, "status_code", None) or getattr(e, "code", None)
    return "timeout" in type(e).__name__.lower() or status in (429, 529)


def vlm_json(prompt: str, images: list[bytes], schema: dict | None = None) -> dict | None:
    """images: JPEG bytes. Returns the model's JSON object, or None if no LLM is configured.
    One extra retry, 2s later, on timeouts / 429 / 529. schema: JSON Schema enforced via Claude structured outputs."""
    p = provider()
    if not p:
        return None
    try:
        return _call(p, prompt, images, schema)
    except Exception as e:
        if not _transient(e):
            raise
        logging.warning("VLM call failed (%s: %s); retrying once in 2s", type(e).__name__, e)
        time.sleep(2)
        return _call(p, prompt, images, schema)


def _call(p: str, prompt: str, images: list[bytes], schema: dict | None = None) -> dict:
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
            # ponytail: schema enforced on Claude only; OpenAI/Gemini keep plain JSON mode
            **({"output_config": {"format": {"type": "json_schema", "schema": schema}}} if schema else {}),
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


if __name__ == "__main__":
    assert _parse('Sure!\n```json\n{"a": {"b": 1}}\n```\nHope that helps {x}') == {"a": {"b": 1}}
    assert _parse('{"a": 1}') == {"a": 1}
    try:
        _parse("no json here")
        raise AssertionError
    except ValueError as e:
        assert "raw response" in str(e)
    class E(Exception):
        status_code = 529
    assert _transient(E()) and not _transient(ValueError())
    print("llm self-check ok")
