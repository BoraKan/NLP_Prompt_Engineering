from __future__ import annotations

import argparse
import json
from pathlib import Path

SAMPLES_PATH_DEFAULT = Path("data/dataset2/samples/dataset2_samples_100.json")
PROMPT_PATH_DEFAULT = Path("prompts/dataset1/zero_shot_en.txt")  # best config: zero-shot
OUT_PATH_DEFAULT = Path("results/dataset2/annotation_jobs/zero_shot_jobs.json")
OUT_PATH_DEFAULT.parent.mkdir(parents=True, exist_ok=True)

LABEL_SET_5 = ["Person", "Location", "Organization", "Time", "Currency"]


def render_prompt(template: str, _id: str, text: str, label_set: list[str]) -> str:
    return (
        template
        .replace("{id}", _id).replace("{_id}", _id)
        .replace("{text}", text).replace("{input_text}", text)
        .replace("{label_set}", ", ".join(label_set))
        .replace("{{", "{").replace("}}", "}")
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=str, default=str(SAMPLES_PATH_DEFAULT))
    ap.add_argument("--prompt", type=str, default=str(PROMPT_PATH_DEFAULT))
    ap.add_argument("--out", type=str, default=str(OUT_PATH_DEFAULT))
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()

    samples_path = Path(args.samples)
    prompt_path = Path(args.prompt)
    out_path = Path(args.out)

    if not samples_path.exists():
        raise FileNotFoundError(f"Samples not found: {samples_path}")
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt not found: {prompt_path}")

    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    template = prompt_path.read_text(encoding="utf-8")

    jobs = []
    for ex in samples[: args.limit]:
        _id = str(ex["id"])
        text = ex["text"]
        jobs.append(
            {
                "id": _id,
                "style": "zero_shot",
                "prompt": render_prompt(template, _id=_id, text=text, label_set=LABEL_SET_5),
                "raw_text": text,
                "label_set": LABEL_SET_5,
                "source_url": ex.get("source_url"),
                "source": ex.get("source"),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved jobs JSON: {out_path} (count={len(jobs)})")


if __name__ == "__main__":
    main()
