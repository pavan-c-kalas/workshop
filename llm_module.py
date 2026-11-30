"""Module 4: Gemini call returning structured JSON. Key comes from .env (never commit it)."""
import json
import os
import re
import time
from dotenv import load_dotenv

load_dotenv()

PROMPT = """You are an academic analyst. Using ONLY the statistics below, reply with valid JSON only
(no markdown) with keys: "overall_summary" (string), "weak_subjects" (list of strings),
"at_risk_students" (list of student ids), "recommendations" (list of strings).
Do not invent numbers.

STATISTICS:
{stats}"""

SKIP = ("lite", "image", "tts", "live", "audio", "embed", "vision", "robotics", "computer", "imagen", "veo")


def parse_json(text):
    fence = chr(96) * 3
    text = text.strip().replace(fence + "json", "").replace(fence, "").strip()
    return json.loads(text)  # raises ValueError if invalid


def _version(name):
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
    return float(m.group(1)) if m else 0.0


def pick_model(client):
    """Use LLM_MODEL from .env if set; otherwise pick the newest Gemini 'flash' model this key can use."""
    chosen = os.getenv("LLM_MODEL")
    if chosen:
        return chosen
    names = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions:
            names.append(m.name.replace("models/", ""))
    pool = [n for n in names if "flash" in n and not any(s in n for s in SKIP)]
    stable = [n for n in pool if "preview" not in n and "exp" not in n]
    candidates = stable or pool
    if not candidates:
        raise RuntimeError("No Gemini flash model found for your key. Set LLM_MODEL in .env.")
    return max(candidates, key=_version)


def get_ai_summary(stats_dict, retries=3):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("API key missing. Add GEMINI_API_KEY to your .env file.")
    from google import genai
    from google.genai import errors

    client = genai.Client(api_key=key)
    try:
        model = pick_model(client)
    except errors.ClientError:
        raise RuntimeError("Could not list models. Check your API key.")
    print(f"[Using model: {model}]")
    prompt = PROMPT.format(stats=json.dumps(stats_dict, indent=2, default=float))
    last_err = None
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model=model, contents=prompt,
                config={"response_mime_type": "application/json"})
            return parse_json(resp.text)
        except errors.ClientError as e:
            if e.code == 429:
                last_err = e
                time.sleep(2 ** attempt * 5)
            elif e.code in (400, 401, 403):
                raise RuntimeError("Invalid API key or bad request. Check your .env file.")
            else:
                raise RuntimeError(f"API error: {e}")
        except errors.ServerError as e:
            last_err = e
            time.sleep(2)
        except (ValueError, TypeError) as e:
            last_err = e
    raise RuntimeError(f"LLM failed after {retries} tries: {last_err}")