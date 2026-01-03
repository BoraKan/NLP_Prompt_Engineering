from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import spacy
from spacy.scorer import Scorer
from spacy.training import Example


# 5-label set (senin evaluator ile aynı)
LABELS_5 = ["PERSON", "LOCATION", "ORGANIZATION", "TIME", "CURRENCY"]


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                yield json.loads(s)


# ---- Aynı helper’lar: eval_dataset1_ner.py ile birebir mantık ----
def detok(tokens: List[str]) -> str:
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
    # eval_dataset1_ner.py ile aynı mapping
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


def normalize_pred_label(lab: str) -> str:
    x = (lab or "").strip().upper()
    # bazı LLM’ler ORG/PER/LOC vb. döndürebiliyor
    if x in ("PER", "PERSON"):
        return "PERSON"
    if x in ("ORG", "ORGANIZATION"):
        return "ORGANIZATION"
    if x in ("LOC", "LOCATION", "GPE", "FAC"):
        return "LOCATION"
    if x in ("DATE", "TIME"):
        return "TIME"
    if x in ("MONEY", "CURRENCY"):
        return "CURRENCY"
    return x


def load_preds(preds_path: Path) -> Dict[str, List[dict]]:
    """
    SENİN DOSYA FORMATIN:
      rec["parsed"]["entities"] içinde label,start,end var.
    """
    out: Dict[str, List[dict]] = {}
    for rec in read_jsonl(preds_path):
        rid = rec.get("id")
        parsed = rec.get("parsed") if isinstance(rec.get("parsed"), dict) else None
        ents = parsed.get("entities", []) if parsed else []
        clean = []
        for e in ents:
            if not isinstance(e, dict):
                continue
            lab = normalize_pred_label(str(e.get("label", "")))
            s = e.get("start")
            ed = e.get("end")
            if lab in LABELS_5 and isinstance(s, int) and isinstance(ed, int) and ed > s:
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


def spans_from_offsets(doc, ents: List[dict], alignment_mode: str = "expand"):
    spans = []
    dropped = 0
    for e in ents:
        s, ed, lab = int(e["start"]), int(e["end"]), str(e["label"])
        sp = doc.char_span(s, ed, label=lab, alignment_mode=alignment_mode)
        if sp is None:
            dropped += 1
        else:
            spans.append(sp)

    spans = sorted(spans, key=lambda x: (x.start_char, -(x.end_char - x.start_char)))
    filtered = []
    last_end = -1
    for sp in spans:
        if sp.start_char >= last_end:
            filtered.append(sp)
            last_end = sp.end_char
    return filtered, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--preds_root", required=True)
    ap.add_argument("--out_csv", default="results/dataset1/spacy_eval_summary.csv")
    ap.add_argument("--alignment", default="expand", choices=["expand", "contract", "strict"])
    args = ap.parse_args()

    samples = Path(args.samples)
    gold = Path(args.gold)
    preds_root = Path(args.preds_root)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    nlp = spacy.blank("en")

    id2text, id2gold = load_gold(gold, samples)

    styles = ["zero_shot", "few_shot", "cot"]
    model_dirs = sorted([p for p in preds_root.iterdir() if p.is_dir()])

    rows = []

    print("\n[Sanity] samples:", len(id2text), " gold(overlap):", len(id2gold))

    for model_dir in model_dirs:
        for style in styles:
            pred_file = model_dir / f"{style}_preds_with_offsets.jsonl"
            if not pred_file.exists():
                continue

            preds = load_preds(pred_file)

            # --- Count-based (senin mevcut evaluator ile aynı mantık) ---
            tp = fp = fn = 0
            for rid in id2gold.keys():
                g = id2gold.get(rid, [])
                p = preds.get(rid, [])
                a, b, c = counts_micro(g, p)
                tp += a; fp += b; fn += c
            P_cnt, R_cnt, F1_cnt = prf(tp, fp, fn)

            # --- spaCy scoring ---
            examples = []
            dropped_gold = 0
            dropped_pred = 0
            kept = 0
            for rid, text in id2text.items():
                if rid not in id2gold:
                    continue
                ref_doc = nlp.make_doc(text)
                pred_doc = nlp.make_doc(text)

                ref_spans, dg = spans_from_offsets(ref_doc, id2gold[rid], alignment_mode=args.alignment)
                pred_spans, dp = spans_from_offsets(pred_doc, preds.get(rid, []), alignment_mode=args.alignment)

                ref_doc.ents = ref_spans
                pred_doc.ents = pred_spans

                dropped_gold += dg
                dropped_pred += dp

                examples.append(Example(pred_doc, ref_doc))
                kept += 1

            scores = Scorer().score(examples) if examples else {"ents_p":0.0,"ents_r":0.0,"ents_f":0.0}

            rows.append({
                "model": model_dir.name,
                "style": style,
                "evaluated": kept,
                "spacy_precision_micro": scores["ents_p"],
                "spacy_recall_micro": scores["ents_r"],
                "spacy_f1_micro": scores["ents_f"],
                "count_precision_micro": P_cnt,
                "count_recall_micro": R_cnt,
                "count_f1_micro": F1_cnt,
                "dropped_gold_spans": dropped_gold,
                "dropped_pred_spans": dropped_pred,
            })

    # print summary
    print("\nMODEL".ljust(32), "STYLE".ljust(10), "N".rjust(5), "spaCy F1".rjust(10), "Count F1".rjust(10), "dG".rjust(6), "dP".rjust(6))
    print("-"*80)
    for r in rows:
        print(
            r["model"].ljust(32),
            r["style"].ljust(10),
            str(r["evaluated"]).rjust(5),
            f'{r["spacy_f1_micro"]:.4f}'.rjust(10),
            f'{r["count_f1_micro"]:.4f}'.rjust(10),
            str(r["dropped_gold_spans"]).rjust(6),
            str(r["dropped_pred_spans"]).rjust(6),
        )

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\nSaved:", out_csv)


if __name__ == "__main__":
    main()
