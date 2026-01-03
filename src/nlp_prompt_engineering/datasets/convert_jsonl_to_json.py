# src/nlp_prompt_engineering/datasets/convert_jsonl_to_json.py
from __future__ import annotations

import json
from pathlib import Path


def jsonl_to_json(jsonl_path: Path, json_path: Path) -> None:
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # Adjust these if your paths differ
    jsonl_path = Path("data/dataset1/dataset1_150.jsonl")
    json_path = Path("data/dataset1/dataset1_150.json")

    jsonl_to_json(jsonl_path, json_path)
    print(f"[OK] Wrote JSON: {json_path.resolve()}")
