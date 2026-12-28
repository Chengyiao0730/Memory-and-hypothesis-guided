"""Frozen Chat Completions client. Only allow validated choices to reach the policy."""
import hashlib
import json
import math
import os
import time
from urllib.parse import urlsplit

from .report import read, save

SYSTEM = """You plan local tests for an offline scientific optimization benchmark. Maximize the objective score.
Use only the provided past observations. Select one listed local modification option relative to the anchor.
Choose a useful test and predict whether the objective increases or decreases by at least the stated
threshold relative to the anchor. Return only JSON with option (letter), direction (up or down),
evidence (nonempty array of supplied integer IDs), confidence (0 to 1), and region (a [low,high]
numeric exploration interval within the stated bounds containing the test value, or null when bounds
is null). Do not add free text. These are predictions, not measurements."""


def validate_service(o):
    url = urlsplit(o["base_url"])
    if (url.scheme not in ("http","https") or not url.hostname or url.username is not None
            or url.query or url.fragment or not o["model"].strip()):
        raise ValueError("Set a valid Planner base_url (without credentials/query) and model in config.py")
    if o["token_field"] not in ("max_tokens","max_completion_tokens") or o["max_tokens"]<1:
        raise ValueError("Invalid Planner token options")
    if o["retries"]<0 or o["timeout"]<=0:
        raise ValueError("Invalid Planner retries/timeout")
    if o["require_key"] and not os.getenv(o["key_env"]):
        raise ValueError("Set the environment variable "+o["key_env"]+" before starting the Planner")


def validate_answer(data, request):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    opt = data.get("option")
    if not isinstance(opt, str) or opt not in request["options"] or data.get("direction") not in ("up","down"):
        raise ValueError("Invalid choice or direction")
    cited = data.get("evidence")
    if not isinstance(cited, list) or not cited or any(type(x)!=int or x not in request["evidence"] for x in cited):
        raise ValueError("Unknown evidence")
    number = lambda v: type(v) in (int,float) and math.isfinite(v)
    if not number(data.get("confidence")) or not 0<=data["confidence"]<=1:
        raise ValueError("Invalid confidence")
    item = request["options"][opt]
    bounds, region = item.get("bounds"), data.get("region")
    if bounds:
        if (not isinstance(region, list) or len(region)!=2 or not all(map(number, region))
                or not bounds[0]<=region[0]<=item["value"]<=region[1]<=bounds[1]):
            raise ValueError("Invalid numeric region")
    elif region is not None:
        raise ValueError("Non-numeric options require a null region")
    return dict(option=opt, direction=data["direction"], evidence=list(dict.fromkeys(cited)),
                confidence=data["confidence"], region=region)


def _sanitize_last_attempt(parsed, request):
    if not isinstance(parsed, dict) or parsed.get("option") not in request["options"]:
        return parsed
    valid_ids = set(request["evidence"])
    cited = parsed.get("evidence")
    if isinstance(cited, list):
        kept = []
        for x in cited:
            if isinstance(x, str) and x.lstrip("E").isdigit():
                x = int(x.lstrip("E"))
            if type(x) is int and x in valid_ids:
                kept.append(x)
        parsed["evidence"] = kept or [request["anchor"]]
    else:
        parsed["evidence"] = [request["anchor"]]
    conf = parsed.get("confidence")
    if type(conf) in (int, float) and math.isfinite(conf):
        parsed["confidence"] = min(1.0, max(0.0, float(conf)))
    else:
        parsed["confidence"] = 0.5
    item = request["options"][parsed["option"]]
    b = item.get("bounds")
    if b:
        reg = parsed.get("region")
        if isinstance(reg, list) and len(reg) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in reg):
            lo, hi = sorted(reg)
            lo = max(b[0], min(lo, item["value"]))
            hi = min(b[1], max(hi, item["value"]))
            parsed["region"] = [lo, hi]
        else:
            parsed["region"] = [item["value"], item["value"]]
    elif parsed.get("region") is not None:
        parsed["region"] = None
    return parsed


def ask(request, service, cache=None, system_prompt=None):
    sys_msg = SYSTEM if system_prompt is None else system_prompt
    signature = hashlib.sha256(json.dumps([sys_msg, request, service], sort_keys=True).encode()).hexdigest()
    if cache and cache.is_file():
        data = read(cache)
        if data["signature"] != signature:
            raise RuntimeError("Planner request changed on resume. Use a new RUN_NAME.")
        validate_answer(data["answer"], request)
        return data
    start = time.perf_counter()
    events = []
    if service.get("mock"):
        key = next(iter(request["options"]))
        choice = request["options"][key]
        answer = validate_answer(dict(option=key, direction="up", evidence=[request["anchor"]],
                                 confidence=0.5, region=[choice["value"]]*2 if choice.get("bounds") else None), request)
        model = "offline-mock"
    else:
        import requests
        validate_service(service)
        url = service["base_url"].rstrip("/") + "/chat/completions"
        headers = {}
        key = os.getenv(service["key_env"])
        if key:
            headers["Authorization"] = "Bearer " + key
        payload = {"model": service["model"],
                   "messages": [{"role": "system", "content": sys_msg},
                                {"role": "user", "content": json.dumps(request, ensure_ascii=False)}],
                   service["token_field"]: service["max_tokens"]}
        if service["temperature"] is not None:
            payload["temperature"] = service["temperature"]
        if service["json_mode"]:
            payload["response_format"] = {"type": "json_object"}
        if "qwen" in service["model"].lower():
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        last_err, last_raw = None, None
        for attempt in range(service["retries"] + 1):
            event = {"status": "network_error"}
            events.append(event)
            req_payload = dict(payload)
            if attempt > 0 and last_err:
                req_payload["messages"] = [
                    *payload["messages"],
                    {"role": "assistant", "content": last_raw or ""},
                    {"role": "user", "content": f"Invalid response ({last_err}). Allowed evidence IDs are strictly {request['evidence']}. Return ONLY valid JSON; set region to null when bounds is null."},
                ]
                if "temperature" in req_payload:
                    req_payload["temperature"] = min(0.7, max(req_payload["temperature"], 0.25 * attempt))
            try:
                r = requests.post(url, json=req_payload, headers=headers, timeout=service["timeout"], allow_redirects=False)
                if r.status_code != 200:
                    event["status"] = f"http_{r.status_code}"
                    if r.status_code not in (408, 429) and r.status_code < 500:
                        raise RuntimeError(f"Planner HTTP {r.status_code}. Check service settings.")
                else:
                    event["status"] = "invalid"
                    result = r.json()
                    usage = result.get("usage") or {}
                    for k in ("prompt_tokens", "completion_tokens"):
                        if type(usage.get(k)) is int:
                            event[k] = usage[k]
                    model = result.get("model", service["model"])
                    content = (result["choices"][0]["message"].get("content") or "").strip()
                    last_raw = content
                    if "</think>" in content:
                        content = content.split("</think>", 1)[1].strip()
                    if content.startswith("```"):
                        content = content.split("\n", 1)[-1]
                        if content.endswith("```"):
                            content = content[:-3].strip()
                    parsed = json.loads(content)
                    if attempt == service["retries"]:
                        parsed = _sanitize_last_attempt(parsed, request)
                    answer = validate_answer(parsed, request)
                    event["status"] = "ok"
                    break
            except (requests.RequestException, KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                print(f"[Planner attempt {attempt+1}] {last_err}", flush=True)
            if attempt == service["retries"]:
                raise RuntimeError(f"Planner failed after {len(events)} attempts ({event['status']}). "
                                   "No fallback to a different model. Correct the service and resume.")
            time.sleep(min(2 ** attempt, 8))
    data = dict(signature=signature, request=request, model=model, answer=answer, events=events,
                seconds=time.perf_counter() - start)
    if cache:
        save(cache, data)
    return data
