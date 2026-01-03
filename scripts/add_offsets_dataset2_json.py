from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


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
    """
    Conservative variants:
    - strip
    - curly quotes -> straight
    - en/em dash -> hyphen
    """
    t = text or ""
    variants = [t, t.strip()]

    ts = t.strip()
    variants.append(ts.replace("’", "'"))
    variants.append(ts.replace("–", "-").replace("—", "-"))

    # collapse duplicates
    uniq, seen = [], set()
    for v in variants:
        v = v.strip()
        if v and v not in seen:
            uniq.append(v)
            seen.add(v)
    return uniq


def choose_position(raw_text: str, ent_text: str, occupied: List[Tuple[int, int]]) -> Tuple[Optional[int], Optional[int], str, str]:
    """
    Returns (start, end, status, matched_variant)
    status in {"ok", "ambiguous", "overlap", "not_found"}.
    """
    for v in build_variants(ent_text):
        occ = find_all(raw_text, v)
        if not occ:
            continue

        status = "ok" if len(occ) == 1 else "ambiguous"

        # prefer non-overlapping
        for pos in occ:
            span = (pos, pos + len(v))
            if not any(overlaps(span, o) for o in occupied):
                return span[0], span[1], status, v

        # all overlapped -> pick first
        pos = occ[0]
        span = (pos, pos + len(v))
        return span[0], span[1], "overlap", v

    return None, None, "not_found", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs_json", required=True, help="Dataset2 jobs JSON (list) with raw_text")
    ap.add_argument("--preds_json", required=True, help="Dataset2 preds JSON (list) with parsed.entities[].text")
    ap.add_argument("--out_json", required=True, help="Output JSON path (preds_with_offsets.json)")
    args = ap.parse_args()

    jobs_path = Path(args.jobs_json)
    preds_path = Path(args.preds_json)
    out_path = Path(args.out_json)

    jobs = load_json(jobs_path)
    preds = load_json(preds_path)

    # id -> raw_text
    id2text: Dict[str, str] = {}
    for j in jobs:
        rid = j.get("id")
        raw = j.get("raw_text")
        if isinstance(rid, str) and isinstance(raw, str):
            id2text[rid] = raw

    total_entities = 0
    ok = amb = ov = nf = 0

    out_recs = []
    for rec in preds:
        rid = rec.get("id")
        parsed = rec.get("parsed")
        if not isinstance(rid, str):
            out_recs.append(rec)
            continue

        raw_text = id2text.get(rid)
        if not isinstance(raw_text, str):
            rec["offset_warning"] = "missing_raw_text_for_id"
            out_recs.append(rec)
            continue

        # pass-through errors
        if "error_http_status" in rec or parsed is None:
            out_recs.append(rec)
            continue

        if not isinstance(parsed, dict):
            rec["offset_warning"] = "parsed_not_dict"
            out_recs.append(rec)
            continue

        ents = parsed.get("entities", [])
        if not isinstance(ents, list):
            rec["offset_warning"] = "entities_missing_or_not_list"
            out_recs.append(rec)
            continue

        # assign longer first to reduce overlaps
        indexed = list(enumerate(ents))
        indexed.sort(key=lambda x: len((x[1].get("text") or "")) if isinstance(x[1], dict) else 0, reverse=True)

        occupied: List[Tuple[int, int]] = []
        warnings = []

        for idx, e in indexed:
            if not isinstance(e, dict):
                continue
            t = (e.get("text") or "")
            lab = e.get("label")
            if not t or not lab:
                continue

            total_entities += 1
            s, ed, status, matched = choose_position(raw_text, t, occupied)

            if status == "ok":
                ok += 1
            elif status == "ambiguous":
                amb += 1
                warnings.append({"type": "ambiguous", "text": t, "matched": matched})
            elif status == "overlap":
                ov += 1
                warnings.append({"type": "overlap", "text": t, "matched": matched})
            else:
                nf += 1
                warnings.append({"type": "not_found", "text": t})

            if s is not None and ed is not None:
                e["start"] = int(s)
                e["end"] = int(ed)
                occupied.append((int(s), int(ed)))

        # sort by start for nicer output
        def sort_key(ent):
            if isinstance(ent, dict) and isinstance(ent.get("start"), int):
                return ent["start"]
            return 10**18

        parsed["entities"] = sorted(ents, key=sort_key)
        rec["parsed"] = parsed
        if warnings:
            rec["offset_warnings"] = warnings

        out_recs.append(rec)

    save_json(out_path, out_recs)

    print(f"Saved: {out_path}")
    print(f"Entities total={total_entities}")
    print(f"ok={ok}, ambiguous={amb}, overlap={ov}, not_found={nf}")


if __name__ == "__main__":
    main()
