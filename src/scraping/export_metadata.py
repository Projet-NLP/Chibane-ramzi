#!/usr/bin/env python3
"""
export_metadata.py : exporte les MÉTADONNÉES du corpus collecté (sans le texte des livres).

Entrée  : data/raw/student_2_books.jsonl   (produit par scraper_safahat.py)
Sortie  : data/metadata/student_2_books.csv
          colonnes : id, title, author, theme, url, student_id, n_chapters, n_words

Pourquoi : les textes des livres ne sont pas redistribuables (voir data/README.md) ; ce fichier,
lui, peut être versionné et permet de reconstruire exactement le même corpus.

Usage :
  python -m src.scraping.export_metadata
"""
import argparse
import csv
import json
from pathlib import Path

COLUMNS = ["id", "title", "author", "theme", "url", "student_id", "n_chapters", "n_words"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Export des métadonnées du corpus (sans texte)")
    ap.add_argument("--input", default="data/raw/student_2_books.jsonl")
    ap.add_argument("--output", default="data/metadata/student_2_books.csv")
    args = ap.parse_args()

    rows = []
    with Path(args.input).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({"id": r["id"], "title": r["title"], "author": r["author"], "theme": r["theme"],
                         "url": r["url"], "student_id": r["student_id"],
                         "n_chapters": r.get("n_chapters", ""), "n_words": len(r["text"].split())})
    rows.sort(key=lambda r: (r["theme"], r["id"]))          # ordre stable : thème puis id
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} livres -> {out}")


if __name__ == "__main__":
    main()
