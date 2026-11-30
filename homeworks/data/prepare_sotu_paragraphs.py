"""Rebuild the HW2 paragraph data using Python's standard library.

Run this script from any working directory. It reads the existing course SOTU
file and writes sotu_paragraphs.csv alongside the script; no download is needed.
The source is legacy teaching material, whose original archive is not documented.
This modern delivered-speech subset is a teaching corpus, not a representative
sample of presidents, parties, or political language.
"""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def main():
    folder = Path(__file__).resolve().parent
    source = folder.parents[1] / "meeting_slides" / "meeting_07" / "sotu.csv"
    output = folder / "sotu_paragraphs.csv"
    csv.field_size_limit(10_000_000)
    with source.open(encoding="utf-8", newline="") as stream:
        speeches = [
            row for row in csv.DictReader(stream)
            if row["sotu_type"] == "speech" and 1950 <= int(row["year"]) <= 2020
        ]

    records = []
    for speech in speeches:
        # Source paragraphs are separated by blank lines. Single line breaks
        # remain inside paragraphs. Count original split positions, including
        # any empty opening paragraph, before filtering.
        paragraphs = re.split(r"\n\s*\n", speech["text"])
        for index, paragraph in enumerate(paragraphs, start=1):
            text = re.sub(r"\[[^\]]*\]", "", paragraph)
            text = re.sub(r"\s+", " ", text).strip()
            count = len(re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower()))
            if count < 35:
                continue
            source_id = int(speech["X"])
            records.append({
                "source_row_id": source_id,
                "paragraph_id": f"sotu_{source_id}_p{index:03d}",
                "paragraph_index": index,
                "president": speech["president"],
                "year": int(speech["year"]),
                "party": speech["party"],
                "sotu_type": speech["sotu_type"],
                "text": text,
                "token_count": count,
            })

    # Preserve source and paragraph order. Repeated texts are not deduplicated.
    fields = [
        "source_row_id", "paragraph_id", "paragraph_index", "president",
        "year", "party", "sotu_type", "text", "token_count",
    ]
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "rows": len(records),
        "speeches_selected": len(speeches),
        "speeches_retained": len({row["source_row_id"] for row in records}),
        "year_range": [min(row["year"] for row in records), max(row["year"] for row in records)],
        "party_paragraph_counts": dict(Counter(row["party"] for row in records)),
        "party_speech_counts": dict(Counter(row["party"] for row in speeches)),
        "token_count_min": min(row["token_count"] for row in records),
        "token_count_max": max(row["token_count"] for row in records),
        "token_count_total": sum(row["token_count"] for row in records),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
