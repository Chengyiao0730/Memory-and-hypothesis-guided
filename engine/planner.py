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


FINITE_SYSTEM = """Plan one local test to maximize the objective score in a finite table.
Each option specifies ONE complete, fixed configuration. Numeric parameters describe that
configuration only. Every option has null bounds. Choose one of the supplied option letters.
Use only the supplied past observations as evidence. Predict whether the selected option's
score will rise or fall by at least minimum_change relative to the anchor.
Return exactly one JSON object with these five fields:
- option: a single letter present in options
- direction: "up" or "down"
- evidence: a nonempty array of integer IDs from the supplied evidence list
- confidence: a number between 0 and 1 inclusive
- region: the JSON literal null
Always write "region": null, including for numeric configurations. Never give a range,
array, object or string for region. Output JSON only. These are predictions, not measurements."""


# HPLC peak-area objective and axes follow Olympus (arXiv:2010.04153, table IX).
HPLC_E3_SYSTEM = """Choose one complete injection setup for an automated HPLC experiment.
Maximize y, the mean chromatographic peak area for a measured setup. Zero is a recorded low response.
The three volumes are in mL. sample_loop is loop capacity, additional_volume is extra sample draw,
and tubing_volume describes the drive volume. sample_flow is the draw rate in mL/min,
push_speed is pump frequency in Hz and wait_time is in seconds.

Use the supplied measurements only. Compare the current best (anchor) with recent observations.
Assess sample loading and delivery together. A larger loop can hold more sample, but its benefit
may depend on filling, transport and timing. Check whether the measured examples support the change.
Compare options as complete settings. Changes in several controls can interact. Compare values within
each control, since the controls have different units. Codes are identifiers. No option has a measured y.
Prefer a plausible improvement in peak area. If evidence is weak, choose a useful test with upside
and reduce confidence. Avoid choosing an obvious failure just because its sign is easy to predict.
Predict the direction of change from the anchor by at least minimum_change and cite supporting
observation IDs. Select only a listed option. Every configuration is fixed and has null bounds.

Return one JSON object only. Use exactly these keys:
"option" (one supplied letter), "direction" ("up" or "down"), "evidence" (a nonempty array of
supplied integer IDs), "confidence" (number from 0 to 1), "region" (JSON null).
Always write "region": null, even for numeric controls. Do not supply an interval or extra text."""


# Tables have fixed, complete candidates. Only Catechol returns a numeric region.
_FIXED_E3_CONTRACT = """Use only supplied observations. First choose the unmeasured option with the
best plausible score, then predict its direction versus the anchor. Each letter is a complete
configuration. Compare the changed fields jointly. Never treat option order or a code as a score.
The validation threshold is minimum_change. If the likely change is smaller, forecast its sign
with low confidence. A small observed change will be inconclusive. Never select a poor option
just to predict a drop. Do not claim an increase above the normalized ceiling of 1.
Return exactly one JSON object with these five keys and no explanation.
"option" is one supplied letter. "direction" is "up" or "down". "evidence" is a nonempty array
of integer IDs from evidence. "confidence" is a number in [0,1]. "region" is always JSON null.
The options have null bounds, including when their fields are numeric. Never return an interval."""


SUZUKI_E3_SYSTEM = (
    """Maximize normalized Suzuki-Miyaura coupling yield in a fixed reaction screen.
Each code has five categorical symbols for reactant 1, reactant 2, ligand, base and solvent.
The palladium catalyst is fixed. A and B in the ligand position are category IDs 10 and 11.
The two reactant columns can exchange chemical roles across pairs. Read their actual structures.
A blank ligand or base is a valid recorded level. Treat distinct category IDs as unordered.
Compare the anchor with recent experiments sharing its reactant pair. For a matched pair,
inspect which ligand, base or solvent changed. For a different pair, reconsider compatibility
of all components. Transfer a pattern only if the observations support it. Multiple simultaneous
changes give evidence about the full combination, with no isolated effect established.
"""
    + _FIXED_E3_CONTRACT
)


SVM_E3_SYSTEM = (
    """Maximize the normalized validation score of an SVM in a discrete HPO-B table.
Parameter values are encoded coordinates. Compare cost within a kernel group. Read the kernel
one-hot columns together. The _INVALID label is a recorded category and its rows are legal.
A .na flag of 1 masks the corresponding value, including a placeholder zero. Ignore masked
values. When available, compare gamma jointly with cost or degree jointly with cost.
Small positive coordinates may share a rounded code prefix. Use the supplied parameter values
for comparison. The suffix only disambiguates rows. Look for improvements even near the ceiling.
A close gain can be useful even when it cannot meet the validation threshold.
"""
    + _FIXED_E3_CONTRACT
)


XGBOOST_E3_SYSTEM = (
    """Maximize the normalized validation score of an XGBoost configuration in HPO-B.
Treat parameter values as encoded coordinates. Read the booster one-hot indicators first.
The _INVALID label is a recorded category and its rows are legal. A .na flag of 1 masks the
corresponding value. Ignore masked placeholders. Compare eta with nrounds when available,
and alpha with lambda. For gblinear, focus on learning rate and regularization. When tree
controls are active, compare max_depth and min_child_weight together with subsample and column
sampling. Avoid inferring model quality from nthread. Several parameters can shift together.
Use observed scores to judge which combinations are promising. Code suffixes only distinguish rows.
"""
    + _FIXED_E3_CONTRACT
)


CATECHOL_E3_SYSTEM = """Choose a one-variable experiment for catechol reaction optimization.
Maximize the measured composite objective. It rewards combined product yield and the fraction
of product 2, with penalties for higher temperature and longer residence time. A setting can
improve conversion and still lower the objective. Compare only the supplied objective scores.
The two solvent identities are categorical. SolventB% is a fraction from 0 to 1. Compare its
effect within the same solvent pair when possible. Compare time and temperature jointly when
judging the plausibility of each single change. Never infer individual yields from the objective.
Each option replaces one field of the anchor, leaving all others fixed. Choose one promising
listed option. Predict the score change versus the anchor using minimum_change as the threshold.
Lower confidence if effects are confounded or small. Cite only supplied observation IDs.
Return one JSON object only. Use "option" (one supplied letter), "direction" ("up" or "down"),
"evidence" (nonempty array of supplied integer IDs), "confidence" (number in [0,1]) and "region".
For null bounds write "region": null. For numeric bounds write "region": [low, high] such that
bounds[0] <= low <= value <= high <= bounds[1]. A point interval [value, value] is allowed."""


FINITE_E3_SYSTEMS = {
    "hplc": HPLC_E3_SYSTEM,
    "suzuki": SUZUKI_E3_SYSTEM,
    "svm": SVM_E3_SYSTEM,
    "xgboost": XGBOOST_E3_SYSTEM,
}
_E3_VARIANTS = {prompt: f"{name}-e3-v1" for name, prompt in FINITE_E3_SYSTEMS.items()}
_E3_VARIANTS[CATECHOL_E3_SYSTEM] = "catechol-e3-v1"


def _is_fixed_menu(request):
    """Identify table menus by their structure. Catechol uses scalar option values."""
    options = request.get("options")
    return bool(options) and all(
        item.get("bounds") is None
        and isinstance(item.get("value"), dict)
        and "code" in item["value"]
        and "parameters" in item["value"]
        for item in options.values()
    )


def validate_service(o):
    url = urlsplit(o["base_url"])
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or not o["model"].strip()
    ):
        raise ValueError("Set a valid Planner base_url (without credentials/query) and model in config.py")
    if o["token_field"] not in ("max_tokens", "max_completion_tokens") or o["max_tokens"] < 1:
        raise ValueError("Invalid Planner token options")
    if o["retries"] < 0 or o["timeout"] <= 0:
        raise ValueError("Invalid Planner retries/timeout")
    if o["require_key"] and not os.getenv(o["key_env"]):
        raise ValueError("Set the environment variable " + o["key_env"] + " before starting the Planner")


def validate_answer(data, request):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    opt = data.get("option")
    if (
        not isinstance(opt, str)
        or opt not in request["options"]
        or data.get("direction") not in ("up", "down")
    ):
        raise ValueError("Invalid choice or direction")
    cited = data.get("evidence")
    if (
        not isinstance(cited, list)
        or not cited
        or any(type(x) != int or x not in request["evidence"] for x in cited)
    ):
        raise ValueError("Unknown evidence")
    number = lambda v: type(v) in (int, float) and math.isfinite(v)
    if not number(data.get("confidence")) or not 0 <= data["confidence"] <= 1:
        raise ValueError("Invalid confidence")
    item = request["options"][opt]
    bounds, region = item.get("bounds"), data.get("region")
    if bounds:
        if (
            not isinstance(region, list)
            or len(region) != 2
            or not all(map(number, region))
            or not bounds[0] <= region[0] <= item["value"] <= region[1] <= bounds[1]
        ):
            raise ValueError("Invalid numeric region")
    elif region is not None:
        raise ValueError("Non-numeric options require a null region")
    return dict(
        option=opt,
        direction=data["direction"],
        evidence=list(dict.fromkeys(cited)),
        confidence=data["confidence"],
        region=region,
    )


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
        if (
            isinstance(reg, list)
            and len(reg) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in reg)
        ):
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
    variant = _E3_VARIANTS.get(system_prompt)
    fixed_menu = _is_fixed_menu(request)
    sys_msg = FINITE_SYSTEM if fixed_menu else SYSTEM
    if system_prompt is not None:
        sys_msg = system_prompt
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
        answer = validate_answer(
            dict(
                option=key,
                direction="up",
                evidence=[request["anchor"]],
                confidence=0.5,
                region=[choice["value"]] * 2 if choice.get("bounds") else None,
            ),
            request,
        )
        model = "offline-mock"
    else:
        import requests

        if service.get("local_dir"):
            from .local_infer import local_request as post
        else:
            post = requests.post
        validate_service(service)
        url = service["base_url"].rstrip("/") + "/chat/completions"
        headers = {}
        key = os.getenv(service["key_env"])
        if key:
            headers["Authorization"] = "Bearer " + key
        payload = {
            "model": service["model"],
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
            ],
            service["token_field"]: service["max_tokens"],
        }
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
                correction = (
                    f"Invalid response ({last_err}). Allowed evidence IDs are strictly "
                    f"{request['evidence']}. Return ONLY valid JSON; "
                )
                correction += (
                    'all options are fixed. Always write "region": null.'
                    if fixed_menu
                    else "set region to null when bounds is null."
                )
                req_payload["messages"] = [
                    *payload["messages"],
                    {"role": "assistant", "content": last_raw or ""},
                    {"role": "user", "content": correction},
                ]
                if "temperature" in req_payload:
                    req_payload["temperature"] = min(0.7, max(req_payload["temperature"], 0.25 * attempt))
            try:
                r = post(
                    url,
                    json=req_payload,
                    headers=headers,
                    timeout=service["timeout"],
                    allow_redirects=False,
                )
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
                    # Fixed table entries have no search interval. Record a redundant
                    # region without spending another Planner call to clear that field.
                    if fixed_menu and isinstance(parsed, dict) and parsed.get("region") is not None:
                        parsed["region"] = None
                        event["region_normalized"] = True
                    if attempt == service["retries"]:
                        parsed = _sanitize_last_attempt(parsed, request)
                    answer = validate_answer(parsed, request)
                    event["status"] = "ok"
                    break
            except (
                requests.RequestException,
                KeyError,
                IndexError,
                TypeError,
                AttributeError,
                ValueError,
            ) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                print(f"[Planner attempt {attempt + 1}] {last_err}", flush=True)
            if attempt == service["retries"]:
                raise RuntimeError(
                    f"Planner failed after {len(events)} attempts ({event['status']}). "
                    "No fallback to a different model. Correct the service and resume."
                )
            time.sleep(min(2**attempt, 8))
    data = dict(
        signature=signature,
        request=request,
        model=model,
        answer=answer,
        events=events,
        seconds=time.perf_counter() - start,
    )
    if variant or fixed_menu:
        data["prompt_variant"] = variant or "fixed-menu-null-v1"
    if cache:
        save(cache, data)
    return data
