# src/nlp_prompt_engineering/pipeline/make_annotation_jobs_dataset1.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

SAMPLES_PATH = Path("data/dataset1/samples/dataset1_samples_120.jsonl")  # sende neyse
PROMPTS_DIR = Path("prompts/dataset1")
OUT_DIR = Path("results/dataset1/annotation_jobs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 5 sınıf (senin istediğin)
LABEL_SET_5 = ["PERSON", "LOCATION", "ORGANIZATION", "TIME", "CURRENCY"]

def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def normalize_template(t: str) -> str:
    """
    Template'ler .format() yüzünden {{ }} kullanılarak yazılmışsa
    prompt içine çift süslü parantez basmasın diye tek süslüye çevirir.
    """
    return t.replace("{{", "{").replace("}}", "}")

def render_prompt(template: str, _id: str, text: str, label_set: list[str]) -> str:
    """
    Template içinde şu placeholder varyantlarını destekle:
    {id}, {_id}
    {text}, {input_text}
    {label_set}
    """
    out = template

    replacements = {
        "{id}": _id,
        "{_id}": _id,
        "{text}": text,
        "{input_text}": text,
        "{label_set}": ", ".join(label_set),
    }

    for k, v in replacements.items():
        out = out.replace(k, v)

    # Eğer template hala {{ }} kalıntısı taşıyorsa düzelt
    out = normalize_template(out)

    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=120, help="How many samples to use (e.g., 10 for quick test)")
    ap.add_argument("--shuffle", action="store_true", help="Shuffle samples before limiting")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for shuffle")
    args = ap.parse_args()

    samples = list(read_jsonl(SAMPLES_PATH))
    if args.shuffle:
        import random
        random.seed(args.seed)
        random.shuffle(samples)

    samples = samples[: args.limit]

    templates = {
        "zero_shot": PROMPTS_DIR / "zero_shot_en.txt",
        "few_shot":  PROMPTS_DIR / "few_shot_en.txt",
        "cot":       PROMPTS_DIR / "cot_en.txt",
    }

    out_files = {
        "zero_shot": OUT_DIR / "zero_shot_jobs.jsonl",
        "few_shot":  OUT_DIR / "few_shot_jobs.jsonl",
        "cot":       OUT_DIR / "cot_jobs.jsonl",
    }

    for style, tpath in templates.items():
        template = tpath.read_text(encoding="utf-8")
        out_path = out_files[style]

        with out_path.open("w", encoding="utf-8") as f:
            for ex in samples:
                _id = str(ex["id"])
                text = ex["text"]

                prompt = render_prompt(template, _id=_id, text=text, label_set=LABEL_SET_5)

                # debug için raw_text'i ayrıca koymak çok işine yarar (offset doğrulama vs.)
                job = {
                    "id": _id,
                    "style": style,
                    "prompt": prompt,
                    "raw_text": text,
                    "label_set": LABEL_SET_5,
                }
                f.write(json.dumps(job, ensure_ascii=False) + "\n")

        print(f"Saved jobs: {out_path} (count={len(samples)})")

if __name__ == "__main__":
    main()
