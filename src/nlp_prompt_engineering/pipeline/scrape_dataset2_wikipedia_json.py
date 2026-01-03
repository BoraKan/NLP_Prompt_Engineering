from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

OUT_PATH_DEFAULT = Path("data/dataset2/samples/dataset2_samples_100.json")
OUT_PATH_DEFAULT.parent.mkdir(parents=True, exist_ok=True)

WIKI_RANDOM = "https://en.wikipedia.org/wiki/Special:Random"


def clean_text(s: str) -> str:
    s = re.sub(r"\[\d+\]", "", s)  # [1] citation markers
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_main_paragraphs(html: str, min_chars: int, max_chars: int) -> str | None:
    soup = BeautifulSoup(html, "html.parser")
    content = soup.select_one("#mw-content-text")
    if not content:
        return None

    paras = []
    total = 0
    for p in content.select("p"):
        txt = clean_text(p.get_text(" ", strip=True))
        if len(txt) < 60:
            continue
        paras.append(txt)
        total += len(txt)
        if total >= min_chars:
            break

    if not paras:
        return None

    text = " ".join(paras)[:max_chars].strip()
    if len(text) < min_chars:
        return None
    return text


def make_id(url: str) -> str:
    h = hashlib.md5(url.encode("utf-8")).hexdigest()[:10]
    return f"wiki:{h}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--min_chars", type=int, default=350)
    ap.add_argument("--max_chars", type=int, default=900)
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=str(OUT_PATH_DEFAULT))
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    samples = []

    while len(samples) < args.n:
        r = requests.get(
            WIKI_RANDOM,
            timeout=30,
            allow_redirects=True,
            headers={"User-Agent": "NLP_PromptEngineering/1.0 (Dataset2 scraping for class project)"},
        )
        url = r.url
        if not url or url in seen:
            continue
        seen.add(url)

        text = extract_main_paragraphs(r.text, min_chars=args.min_chars, max_chars=args.max_chars)
        if not text:
            time.sleep(args.sleep)
            continue

        samples.append(
            {
                "id": make_id(url),
                "text": text,
                "source_url": url,
                "source": "wikipedia",
            }
        )
        print(f"[{len(samples)}/{args.n}] {url}")
        time.sleep(args.sleep)

    out_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved JSON: {out_path} (count={len(samples)})")


if __name__ == "__main__":
    main()
