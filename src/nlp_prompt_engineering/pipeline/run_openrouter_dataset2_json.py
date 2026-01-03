from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

DATASET = "dataset2"
JOBS_PATH_DEFAULT = Path(f"results/{DATASET}/annotation_jobs/zero_shot_jobs.json")
OUT_ROOT = Path(f"results/{DATASET}/model_outputs/openrouter")

LABELS_5 = ["Person", "Location", "Organization", "Time", "Currency"]
ALLOWED = set(LABELS_5)

LABEL_FIX = {
    "PERSON": "Person", "person": "Person", "Person": "Person",
    "LOCATION": "Location", "location": "Location", "Location": "Location",
    "ORGANIZATION": "Organization", "organization": "Organization", "Organization": "Organization",
    "TIME": "Time", "time": "Time", "Time": "Time",
    "CURRENCY": "Currency", "currency": "Currency", "Currency": "Currency",

    "ORG": "Organization",
    "LOC": "Location",
    "GPE": "Location",
    "FAC": "Location",
    "DATE": "Time",
    "MONEY": "Currency",
}

def safe_model_slug(model: str) -> str:
    s = (model or "unknown_model").strip()
    s = s.replace("/", "_").replace(":", "_")
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    return s[:120] or "unknown_model"

def extract_json_text(raw: str) -> str:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    if not s.startswith("{"):
        m = re.search(r"\{.*\}", s, flags=re.S)
        if m:
            s = m.group(0).strip()
    return s

def parse_llm_json(raw: str):
    try:
        return json.loads(extract_json_text(raw)), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

def normalize_parsed(parsed: Any) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not isinstance(parsed, dict):
        return None, "parsed_not_dict"

    ents = parsed.get("entities")
    if not isinstance(ents, list):
        return parsed, "entities_missing_or_not_list"

    clean = []
    dropped = 0

    for e in ents:
        if not isinstance(e, dict):
            dropped += 1
            continue

        lab_raw = e.get("label")
        txt = e.get("text", "")

        lab = LABEL_FIX.get(str(lab_raw), None) if lab_raw is not None else None
        if lab not in ALLOWED:
            dropped += 1
            continue

        if not isinstance(txt, str) or not txt.strip():
            dropped += 1
            continue

        # ✅ start/end opsiyonel (yoksa da entity kalsın)
        ent = {"label": lab, "text": txt}

        s = e.get("start")
        ed = e.get("end")
        if isinstance(s, int) and isinstance(ed, int) and s >= 0 and ed > s:
            ent["start"] = int(s)
            ent["end"] = int(ed)

        clean.append(ent)

    parsed["entities"] = clean
    warn = f"dropped_entities={dropped}" if dropped else None
    return parsed, warn


def atomic_write_json(path: Path, obj: Any):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def post_with_retry(url: str, headers: dict, payload: dict, max_tries: int, timeout_s: int):
    last = None
    for attempt in range(max_tries):
        r = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
        last = r
        if r.status_code == 200:
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            sleep_s = (2 ** attempt) + random.uniform(0, 0.5)
            print(f"[{r.status_code}] retrying in {sleep_s:.2f}s (attempt {attempt+1}/{max_tries})")
            time.sleep(sleep_s)
            continue
        return r
    return last

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=str, default=str(JOBS_PATH_DEFAULT))
    ap.add_argument("--style", choices=["zero_shot", "few_shot", "cot"], default="zero_shot")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY missing (.env)")

    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    url = f"{base_url}/chat/completions"

    model = os.getenv("OPENROUTER_MODEL", "").strip()
    if not model:
        raise RuntimeError("OPENROUTER_MODEL missing (.env)")

    app_url = os.getenv("APP_URL", "")
    app_name = os.getenv("APP_NAME", "dataset2-ner")

    min_delay = float(os.getenv("OR_MIN_DELAY_S", "1.0"))
    max_tries = int(os.getenv("OR_MAX_TRIES", "3"))
    timeout_s = int(os.getenv("OR_TIMEOUT_S", "120"))

    jobs_path = Path(args.jobs)
    if not jobs_path.exists():
        raise FileNotFoundError(f"Jobs not found: {jobs_path}")

    jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
    jobs = jobs[: args.limit]

    mslug = safe_model_slug(model)
    out_dir = OUT_ROOT / mslug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.style}_preds.json"

    preds: List[Dict[str, Any]] = []
    done = set()

    if args.resume and out_path.exists():
        preds = json.loads(out_path.read_text(encoding="utf-8"))
        for rec in preds:
            rid = rec.get("id")
            if rid:
                done.add(rid)

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if app_url:
        headers["HTTP-Referer"] = app_url
    if app_name:
        headers["X-Title"] = app_name

    schema_text = (
        "Return ONLY valid JSON. No extra text. No markdown.\n"
        "JSON format:\n"
        "{\n"
        '  "id": "string",\n'
        '  "entities": [\n'
        '    {"label": "Person|Location|Organization|Time|Currency", "text": "string", "start": 0, "end": 1}\n'
        "  ]\n"
        "}\n"
        "Offsets (start/end) must match character indices in the provided text.\n"
    )

    n_ok = n_fail = n_skip = 0

    for job in jobs:
        rid = job["id"]
        if rid in done:
            n_skip += 1
            continue

        prompt = job["prompt"]
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": schema_text},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "stream": False,
        }

        try:
            r = post_with_retry(url, headers, payload, max_tries=max_tries, timeout_s=timeout_s)
            if r is None:
                preds.append({"id": rid, "style": args.style, "model": model, "exception": "No response"})
                n_fail += 1
                atomic_write_json(out_path, preds)
                time.sleep(min_delay)
                continue

            if r.status_code != 200:
                preds.append({
                    "id": rid,
                    "style": args.style,
                    "model": model,
                    "error_http_status": r.status_code,
                    "error_text": (r.text or "")[:4000],
                })
                n_fail += 1
                atomic_write_json(out_path, preds)
                time.sleep(min_delay)
                continue

            data = r.json()
            raw = (data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
            parsed, parse_error = parse_llm_json(raw)

            norm_warn = None
            if parsed is not None:
                parsed, norm_warn = normalize_parsed(parsed)

            preds.append({
                "id": rid,
                "style": args.style,
                "model": model,
                "raw_response": raw,
                "parsed": parsed,
                "parse_error": parse_error,
                "normalize_warning": norm_warn,
                "usage": data.get("usage"),
            })
            n_ok += 1

            atomic_write_json(out_path, preds)
            time.sleep(min_delay)

        except Exception as e:
            preds.append({"id": rid, "style": args.style, "model": model, "exception": f"{type(e).__name__}: {e}"})
            n_fail += 1
            atomic_write_json(out_path, preds)
            time.sleep(min_delay)

    print(f"Dataset2 saved JSON: {out_path} | ok={n_ok} fail={n_fail} skip={n_skip}")

if __name__ == "__main__":
    main()
