# src/nlp_prompt_engineering/datasets/dataset1_loader.py
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

from datasets import load_dataset

from nlp_prompt_engineering.config.config import ProjectConfig

# Technical terms:
# - NER (Named Entity Recognition) -> Adlandırılmış Varlık Tanıma
# - BIO (Begin-Inside-Outside) -> Başla-İçte-Dış
# - Mapping -> Eşleme
# - JSONL (JSON Lines) -> Satır satır JSON

# tner/ontonotes5 tag ids are integers; some installs expose them without ClassLabel.names.
# This label order matches the dataset's label2id / commonly used training scripts. :contentReference[oaicite:2]{index=2}
ID2LABEL: List[str] = [
    "O",
    "B-CARDINAL",
    "B-DATE",
    "I-DATE",
    "B-PERSON",
    "I-PERSON",
    "B-NORP",
    "B-GPE",
    "I-GPE",
    "B-LAW",
    "I-LAW",
    "B-ORG",
    "I-ORG",
    "B-PERCENT",
    "I-PERCENT",
    "B-ORDINAL",
    "B-MONEY",
    "I-MONEY",
    "B-WORK_OF_ART",
    "I-WORK_OF_ART",
    "B-FAC",
    "B-TIME",
    "I-CARDINAL",
    "B-LOC",
    "B-QUANTITY",
    "I-QUANTITY",
    "I-NORP",
    "I-LOC",
    "B-PRODUCT",
    "I-TIME",
    "B-EVENT",
    "I-EVENT",
    "I-FAC",
    "B-LANGUAGE",
    "I-PRODUCT",
    "I-ORDINAL",
    "I-LANGUAGE",
]


@dataclass
class Dataset1Row:
    id: str
    tokens: List[str]
    gold_labels: List[str]
    original_labels: List[str]


class Dataset1Loader:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg

    @staticmethod
    def _strip_bio(label: str) -> str:
        if label == "O":
            return "O"
        return label.split("-", 1)[1] if "-" in label else label

    @staticmethod
    def _map_ontonotes_to_project(entity_type: str) -> str:
        # Project labels: Person, Location, Organization, Time, Currency, O
        if entity_type == "O":
            return "O"
        if entity_type == "PERSON":
            return "Person"
        if entity_type == "ORG":
            return "Organization"
        if entity_type in ("GPE", "LOC", "FAC"):
            return "Location"
        if entity_type in ("DATE", "TIME"):
            return "Time"
        if entity_type == "MONEY":
            return "Currency"
        return "O"

    @staticmethod
    def _write_jsonl(path, rows: List[Dataset1Row]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(
                    json.dumps(
                        {
                            "id": r.id,
                            "tokens": r.tokens,
                            "gold_labels": r.gold_labels,
                            "original_labels": r.original_labels,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def build_and_save(self) -> str:
        cfg = self.cfg

        cfg.data_dir.mkdir(exist_ok=True)
        cfg.results_dir.mkdir(exist_ok=True)
        cfg.dataset1_out_dir.mkdir(parents=True, exist_ok=True)

        ds = load_dataset(cfg.dataset1_name, trust_remote_code=True)
        split = ds[cfg.dataset1_split].shuffle(seed=cfg.seed)

        def length_ok(ex: Dict[str, Any]) -> bool:
            tokens = ex.get("tokens", [])
            return cfg.min_tokens <= len(tokens) <= cfg.max_tokens

        split = split.filter(length_ok)

        n = min(cfg.dataset1_sample_size, len(split))
        split = split.select(range(n))

        if "tags" not in split.column_names:
            raise ValueError(f"Expected 'tags' column, found: {split.column_names}")

        tags_feature = split.features["tags"].feature  # could be ClassLabel OR Value

        rows_out: List[Dataset1Row] = []
        for i, ex in enumerate(split):
            tokens: List[str] = ex["tokens"]
            tags = ex["tags"]  # List[int] or List[str]

            # If already strings:
            if isinstance(tags, list) and (len(tags) == 0 or isinstance(tags[0], str)):
                original_labels = [str(t) for t in tags]

            # If ints:
            elif isinstance(tags, list) and len(tags) > 0 and isinstance(tags[0], int):
                # Prefer ClassLabel names if available
                if hasattr(tags_feature, "names"):
                    label_names = tags_feature.names
                    original_labels = [label_names[t] for t in tags]
                else:
                    # Fallback: use hardcoded ID2LABEL
                    max_id = max(tags)
                    if max_id >= len(ID2LABEL):
                        raise ValueError(
                            f"Tag id {max_id} is out of range for ID2LABEL (len={len(ID2LABEL)})."
                        )
                    original_labels = [ID2LABEL[t] for t in tags]

            else:
                first = tags[0] if isinstance(tags, list) and len(tags) > 0 else None
                raise ValueError(f"Unsupported tags format at row {i}: type={type(tags)} first={first}")

            gold_labels = [self._map_ontonotes_to_project(self._strip_bio(lbl)) for lbl in original_labels]

            if len(tokens) != len(gold_labels):
                raise ValueError(f"Token/label length mismatch at row {i}: {len(tokens)} vs {len(gold_labels)}")

            rows_out.append(
                Dataset1Row(
                    id=f"{cfg.dataset1_name}:{cfg.dataset1_split}:{i}",
                    tokens=tokens,
                    gold_labels=gold_labels,
                    original_labels=original_labels,
                )
            )

        self._write_jsonl(cfg.dataset1_out_path, rows_out)
        return str(cfg.dataset1_out_path)


if __name__ == "__main__":
    cfg = ProjectConfig()
    loader = Dataset1Loader(cfg)
    out_path = loader.build_and_save()
    print(f"[OK] Dataset1 saved to: {out_path}")
