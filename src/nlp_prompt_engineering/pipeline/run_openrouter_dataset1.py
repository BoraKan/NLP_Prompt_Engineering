from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()


def slugify_model(model: str) -> str:
    # "google/gemini-2.0-flash-lite-001" -> "google_gemini-2.0-flash-lite-001"
    s = (model or "unknown_model").strip()
    s = s.replace("/", "_").replace(":", "_")
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    return s[:120]


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # resume okurken bozuk satır varsa takılmasın
                print(f"[WARN] Skipping invalid JSONL line {i} in {path}")
                continue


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
        s = extract_json_text(raw)
        return json.loads(s), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def post_with_retry(url: str, headers: dict, payload: dict, max_tries: int, timeout_s: int):
    last = None
    for attempt in range(max_tries):
        r = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
        last = r

        if r.status_code == 200:
            return r

        if r.status_code in (429, 500, 502, 503, 504):
            sleep_s = min((2 ** attempt) + random.uniform(0, 0.5), 3.0)
            print(f"[{r.status_code}] retrying in {sleep_s:.2f}s (attempt {attempt+1}/{max_tries})")
            time.sleep(sleep_s)
            continue

        return r

    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", choices=["zero_shot", "few_shot", "cot"], default="zero_shot")
    ap.add_argument("--limit", type=int, default=None, help="Run only first N jobs")
    ap.add_argument("--resume", action="store_true", help="Skip ids already in output file")
    args = ap.parse_args()

    jobs_path = Path(f"results/dataset1/annotation_jobs/{args.style}_jobs.jsonl")

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY missing (.env).")

    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    url = f"{base_url}/chat/completions"

    model = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-lite-001")
    model_slug = slugify_model(model)

    # >>> model bazlı klasör <<<
    out_dir = Path(f"results/dataset1/model_outputs/openrouter/{model_slug}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.style}_preds.jsonl"

    min_delay_s = float(os.getenv("OR_MIN_DELAY_S", "1.0"))
    max_tries = int(os.getenv("OR_MAX_TRIES", "2"))
    timeout_s = int(os.getenv("OR_TIMEOUT_S", "120"))

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    app_url = os.getenv("APP_URL", "")
    app_name = os.getenv("APP_NAME", "dataset1-ner")
    if app_url:
        headers["HTTP-Referer"] = app_url
    if app_name:
        headers["X-Title"] = app_name

    jobs = list(read_jsonl(jobs_path))
    if args.limit is not None:
        jobs = jobs[: args.limit]

    done_ids = set()
    if args.resume and out_path.exists():
        for rec in read_jsonl(out_path):
            rid = rec.get("id")
            if rid:
                done_ids.add(rid)

    mode = "a" if args.resume else "w"

    print("Using:")
    print("  style     =", args.style)
    print("  model     =", model)
    print("  out_path  =", out_path)
    print("  jobs_path =", jobs_path)

    n_ok = 0
    n_fail = 0

    with out_path.open(mode, encoding="utf-8") as out:
        for job in jobs:
            _id = job["id"]
            if args.resume and _id in done_ids:
                continue

            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": "Return ONLY valid JSON. No extra text. No markdown."},
                    {"role": "user", "content": job["prompt"]},
                ],
                "temperature": 0,
                "stream": False,
            }

            try:
                r = post_with_retry(url, headers, payload, max_tries=max_tries, timeout_s=timeout_s)

                if r is None:
                    n_fail += 1
                    out.write(json.dumps({"id": _id, "style": args.style, "model": model, "exception": "No response"}, ensure_ascii=False) + "\n")
                    time.sleep(min_delay_s)
                    continue

                if r.status_code != 200:
                    n_fail += 1
                    out.write(json.dumps({
                        "id": _id,
                        "style": args.style,
                        "model": model,
                        "error_http_status": r.status_code,
                        "error_text": (r.text or "")[:4000],
                    }, ensure_ascii=False) + "\n")
                    time.sleep(min_delay_s)
                    continue

                data = r.json()
                raw = (data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
                parsed, parse_error = parse_llm_json(raw)

                out.write(json.dumps({
                    "id": _id,
                    "style": args.style,
                    "model": model,
                    "raw_response": raw,
                    "parsed": parsed,
                    "parse_error": parse_error,
                    "usage": data.get("usage"),
                }, ensure_ascii=False) + "\n")

                if parse_error:
                    n_fail += 1
                else:
                    n_ok += 1

                time.sleep(min_delay_s)

            except Exception as e:
                n_fail += 1
                out.write(json.dumps({"id": _id, "style": args.style, "model": model, "exception": f"{type(e).__name__}: {e}"}, ensure_ascii=False) + "\n")
                time.sleep(min_delay_s)

    print(f"Saved: {out_path} | ok={n_ok} fail={n_fail} | style={args.style}")


if __name__ == "__main__":
    main()
