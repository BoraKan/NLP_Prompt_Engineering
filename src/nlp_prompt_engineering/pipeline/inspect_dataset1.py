import json, random, re
from pathlib import Path

SEED = 42
N = 120  # 100-150 arası
random.seed(SEED)

def detokenize(tokens):
    # Basic detokenizer: fixes spaces before punctuation
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:%\)\]\}])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    text = re.sub(r"\s+'", "'", text)
    return text.strip()

# --- Input: JSON example ---
input_path = Path("data/dataset1/dataset1_150.json")
items = json.loads(input_path.read_text(encoding="utf-8"))

# Build raw text field
normalized = []
for i, ex in enumerate(items):
    _id = ex.get("id", i)

    if ex.get("text"):
        text = ex["text"]
    elif ex.get("tokens"):
        text = detokenize(ex["tokens"])
    else:
        continue

    normalized.append({
        "id": _id,
        "text": text,
        # Optional: keep gold fields if needed later
        # "tokens": ex.get("tokens"),
        # "tags": ex.get("tags") or ex.get("labels"),
    })

# Sample 100-150 examples
k = min(N, len(normalized))
sample = random.sample(normalized, k=k)

# Write output under data/dataset1/samples
out_dir = Path("data/dataset1/samples")
out_dir.mkdir(parents=True, exist_ok=True)

out_path = out_dir / f"dataset1_samples_{k}.jsonl"

with out_path.open("w", encoding="utf-8") as f:
    for ex in sample:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")

print("Saved:", out_path, "count:", len(sample))
