from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


LABELS_5 = ["PERSON", "LOCATION", "ORGANIZATION", "TIME", "CURRENCY"]


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                yield json.loads(s)


def detok(tokens: List[str]) -> str:
    """Basic detokenizer (Token birleştirme) for OntoNotes-style tokens."""
    out = ""
    no_space_before = {",", ".", "!", "?", ";", ":", ")", "]", "}", "%", "''", "'s", "n't", "'re", "'ve", "'ll", "'d"}
    for i, t in enumerate(tokens):
        if i == 0:
            out += t
        elif t in no_space_before or t.startswith("'"):
            out += t
        elif out and out[-1] in "([{$":
            out += t
        else:
            out += " " + t
    return out


def build_variants(text: str) -> List[str]:
    variants = [text, text.strip()]
    variants.append(text.replace("’", "'"))
    variants.append(text.replace("–", "-").replace("—", "-"))
    uniq, seen = [], set()
    for v in variants:
        v = v.strip()
        if v and v not in seen:
            uniq.append(v)
            seen.add(v)
    return uniq


def find_all(haystack: str, needle: str) -> List[int]:
    out, start = [], 0
    while True:
        i = haystack.find(needle, start)
        if i == -1:
            break
        out.append(i)
        start = i + 1
    return out


def overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return not (a[1] <= b[0] or b[1] <= a[0])


def choose_position(raw_text: str, ent_text: str, occupied: List[Tuple[int, int]]) -> Tuple[Optional[int], Optional[int], str]:
    """Find ent_text in raw_text (Offset bulma)."""
    for v in build_variants(ent_text):
        occ = find_all(raw_text, v)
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


def map_ontonotes_to_5(typ: str) -> Optional[str]:
    # 18 -> 5 mapping (İstersen burada değiştirirsin)
    if typ == "PERSON":
        return "PERSON"
    if typ == "ORG":
        return "ORGANIZATION"
    if typ in ("LOC", "GPE", "FAC"):
        return "LOCATION"
    if typ in ("DATE", "TIME"):
        return "TIME"
    if typ == "MONEY":
        return "CURRENCY"
    return None


def gold_from_bio(item: dict, raw_text: str) -> List[dict]:
    tokens = item["tokens"]
    bio = item["original_labels"]

    ents: List[dict] = []
    occupied: List[Tuple[int, int]] = []

    i = 0
    while i < len(tokens):
        tag = bio[i]
        if tag.startswith("B-"):
            typ = tag[2:]
            mapped = map_ontonotes_to_5(typ)

            j = i + 1
            while j < len(tokens) and bio[j] == f"I-{typ}":
                j += 1

            if mapped:
                text = detok(tokens[i:j])
                s, e, _ = choose_position(raw_text, text, occupied)
                if s is not None and e is not None:
                    ents.append({"label": mapped, "start": int(s), "end": int(e)})
                    occupied.append((int(s), int(e)))
            i = j
        else:
            i += 1

    return ents


def load_gold(gold_json: Path, samples_jsonl: Path) -> Tuple[Dict[str, str], Dict[str, List[dict]]]:
    id2text = {ex["id"]: ex["text"] for ex in read_jsonl(samples_jsonl)}
    gold = json.loads(gold_json.read_text(encoding="utf-8"))

    id2gold: Dict[str, List[dict]] = {}
    for item in gold:
        rid = item["id"]
        if rid not in id2text:
            continue
        id2gold[rid] = gold_from_bio(item, id2text[rid])
    return id2text, id2gold


def load_preds(preds_path: Path) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for rec in read_jsonl(preds_path):
        rid = rec.get("id")
        parsed = rec.get("parsed") if isinstance(rec.get("parsed"), dict) else None
        ents = parsed.get("entities", []) if parsed else []
        clean = []
        for e in ents:
            if not isinstance(e, dict):
                continue
            lab = str(e.get("label", "")).upper()
            s = e.get("start")
            ed = e.get("end")
            if lab in LABELS_5 and isinstance(s, int) and isinstance(ed, int):
                clean.append({"label": lab, "start": int(s), "end": int(ed)})
        out[rid] = clean
    return out


def counts_micro(gold_ents: List[dict], pred_ents: List[dict], label: Optional[str] = None) -> Tuple[int, int, int]:
    g = [(e["start"], e["end"], e["label"]) for e in gold_ents]
    p = [(e["start"], e["end"], e["label"]) for e in pred_ents]
    if label:
        g = [x for x in g if x[2] == label]
        p = [x for x in p if x[2] == label]
    cg, cp = Counter(g), Counter(p)
    tp = sum(min(cp[k], cg[k]) for k in set(cp) | set(cg))
    fp = sum(cp.values()) - tp
    fn = sum(cg.values()) - tp
    return tp, fp, fn


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return p, r, f1


def discover_pred_files(preds_root: Path) -> List[Tuple[str, str, Path]]:
    out = []
    for model_dir in preds_root.iterdir():
        if not model_dir.is_dir():
            continue
        for style in ("zero_shot", "few_shot", "cot"):
            p = model_dir / f"{style}_preds_with_offsets.jsonl"
            if p.exists():
                out.append((model_dir.name, style, p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True, help="dataset1_150.json (tokens + original_labels)")
    ap.add_argument("--samples", required=True, help="dataset1_samples_120.jsonl (id + raw text)")
    ap.add_argument("--preds_root", required=True, help="results/dataset1/model_outputs/openrouter")
    ap.add_argument("--out_csv", default="results/dataset1/eval_summary.csv")
    args = ap.parse_args()

    gold_json = Path(args.gold)
    samples_jsonl = Path(args.samples)
    preds_root = Path(args.preds_root)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    id2text, id2gold = load_gold(gold_json, samples_jsonl)

    pred_files = discover_pred_files(preds_root)
    if not pred_files:
        raise RuntimeError(f"No *_preds_with_offsets.jsonl found under: {preds_root}")

    rows = []
    for model_name, style, pth in pred_files:
        preds = load_preds(pth)

        tp = fp = fn = 0
        per_label = {lab: [0, 0, 0] for lab in LABELS_5}
        sent_exact = 0
        sent_total = 0

        for rid in id2text.keys():
            g = id2gold.get(rid, [])
            p = preds.get(rid, [])

            tpi, fpi, fni = counts_micro(g, p)
            tp += tpi; fp += fpi; fn += fni

            for lab in LABELS_5:
                a, b, c = counts_micro(g, p, label=lab)
                per_label[lab][0] += a
                per_label[lab][1] += b
                per_label[lab][2] += c

            gset = set((e["start"], e["end"], e["label"]) for e in g)
            pset = set((e["start"], e["end"], e["label"]) for e in p)
            sent_total += 1
            if gset == pset:
                sent_exact += 1

        P, R, F1 = prf(tp, fp, fn)

        row = {
            "model": model_name,
            "style": style,
            "precision_micro": P,
            "recall_micro": R,
            "f1_micro": F1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "sentence_exact_match_rate": (sent_exact / sent_total) if sent_total else 0.0,
        }

        f1s = []
        for lab in LABELS_5:
            p_l, r_l, f1_l = prf(*per_label[lab])
            row[f"precision_{lab.lower()}"] = p_l
            row[f"recall_{lab.lower()}"] = r_l
            row[f"f1_{lab.lower()}"] = f1_l
            f1s.append(f1_l)

        row["f1_macro"] = sum(f1s) / len(f1s)
        rows.append(row)

    rows.sort(key=lambda r: r["f1_micro"], reverse=True)

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== TOP 10 (micro-F1) ===")
    for r in rows[:10]:
        print(f"{r['model']:40s} | {r['style']:8s} | F1={r['f1_micro']:.4f}  P={r['precision_micro']:.4f}  R={r['recall_micro']:.4f}  MacroF1={r['f1_macro']:.4f}")

    best = rows[0]
    print("\n=== BEST ===")
    print(f"Model={best['model']}, style={best['style']}, F1micro={best['f1_micro']:.4f}")
    print(f"\nSaved CSV: {out_csv}")


if __name__ == "__main__":
    main()
