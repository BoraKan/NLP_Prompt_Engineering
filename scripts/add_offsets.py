from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dotenv import load_dotenv

load_dotenv()

def slugify_model(model: str) -> str:
    s = (model or "unknown_model").strip()
    s = s.replace("/", "_").replace(":", "_")
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    return s[:120]


def read_jsonl(p: Path):
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def find_all(haystack: str, needle: str) -> List[int]:
    out = []
    start = 0
    while True:
        i = haystack.find(needle, start)
        if i == -1:
            break
        out.append(i)
        start = i + 1
    return out


def overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return not (a[1] <= b[0] or b[1] <= a[0])


def build_variants(text: str) -> List[str]:
    variants = [text]
    ts = text.strip()
    if ts != text:
        variants.append(ts)
    variants.append(ts.replace("’", "'"))
    variants.append(ts.replace("–", "-").replace("—", "-"))

    seen = set()
    uniq = []
    for v in variants:
        if v and v not in seen:
            uniq.append(v)
            seen.add(v)
    return uniq


def choose_position(raw_text: str, ent_text: str, occupied: List[Tuple[int, int]]) -> Tuple[Optional[int], Optional[int], str]:
    variants = build_variants(ent_text)
    occ_map: Dict[str, List[int]] = {v: find_all(raw_text, v) for v in variants}

    for v in variants:
        occ = occ_map[v]
        if not occ:
            continue

        status = "ok" if len(occ) == 1 else "ambiguous"

        for pos in occ:
            span = (pos, pos + len(v))
            if not any(overlaps(span, o) for o in occupied):
                return span[0], span[1], status

        pos = occ[0]
        span = (pos, pos + len(v))
        return span[0], span[1], "overlap"

    return None, None, "not_found"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", choices=["zero_shot", "few_shot", "cot"], default="zero_shot")
    ap.add_argument("--model", default=None, help="Override model string (defaults to OPENROUTER_MODEL from .env)")
    args = ap.parse_args()

    model = args.model or os.getenv("OPENROUTER_MODEL", "unknown_model")
    model_slug = slugify_model(model)

    jobs_path = Path(f"results/dataset1/annotation_jobs/{args.style}_jobs.jsonl")
    preds_path = Path(f"results/dataset1/model_outputs/openrouter/{model_slug}/{args.style}_preds.jsonl")
    out_path = Path(f"results/dataset1/model_outputs/openrouter/{model_slug}/{args.style}_preds_with_offsets.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Using:")
    print("  style     =", args.style)
    print("  model     =", model)
    print("  jobs_path =", jobs_path)
    print("  preds_path=", preds_path)
    print("  out_path  =", out_path)

    job_map = {j["id"]: j["raw_text"] for j in read_jsonl(jobs_path)}

    total_entities = 0
    ok = ambiguous = overlap_cnt = not_found = 0

    with out_path.open("w", encoding="utf-8") as out:
        for rec in read_jsonl(preds_path):
            if "error_http_status" in rec or rec.get("parsed") is None:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            rid = rec["id"]
            raw_text = job_map.get(rid)
            parsed = rec["parsed"]
            ents = parsed.get("entities", [])

            if not isinstance(raw_text, str):
                rec["offset_warning"] = "missing_raw_text_for_id"
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            indexed = list(enumerate(ents))
            indexed.sort(key=lambda x: len((x[1].get("text") or "")), reverse=True)

            occupied: List[Tuple[int, int]] = []
            warnings = []

            for _, e in indexed:
                t = (e.get("text") or "")
                lab = e.get("label")
                if not t or not lab:
                    continue

                total_entities += 1
                s, ed, status = choose_position(raw_text, t, occupied)

                if status == "ok":
                    ok += 1
                elif status == "ambiguous":
                    ambiguous += 1
                    warnings.append({"type": "ambiguous", "text": t})
                elif status == "overlap":
                    overlap_cnt += 1
                    warnings.append({"type": "overlap", "text": t})
                else:
                    not_found += 1
                    warnings.append({"type": "not_found", "text": t})

                if s is not None and ed is not None:
                    e["start"] = int(s)
                    e["end"] = int(ed)
                    occupied.append((int(s), int(ed)))

            parsed["entities"] = sorted(ents, key=lambda ent: ent.get("start", 10**18))
            rec["parsed"] = parsed
            if warnings:
                rec["offset_warnings"] = warnings

            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Saved: {out_path}")
    print(f"Entities total={total_entities}")
    print(f"ok={ok}, ambiguous={ambiguous}, overlap={overlap_cnt}, not_found={not_found}")


if __name__ == "__main__":
    main()
