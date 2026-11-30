#!/usr/bin/env python3
"""Export the course's embedded GloVe subset without Julia or downloads.

Run from any directory:
    python /path/to/homeworks/data/export_glove_subset.py

The output uses word2vec text format: a 5000 50 header followed by one
word and its 50 coordinates per line. Coordinates are the original embedded
Float32 values, printed with nine significant digits for exact Float32
round-tripping. No normalization, rotation, filtering, or retraining occurs.

Source: Stanford GloVe 6B 50d, supplied through the Gensim data mirror and
embedded in meeting_slides/meeting_08/static_embeddings.jl. Attribution,
download, licensing, and checksum metadata are read from that local file.

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile


WORD_COUNT = 5000
DIMENSION = 50

# These values also catch an accidental transposition or wrong word-row mapping.
# Each cosine is calculated from the unmodified embedded Float32 coordinates.
REFERENCE_COSINES = {
    ("jobs", "employment"): 0.7508386148971161,
    ("king", "queen"): 0.7839043009985899,
    ("france", "paris"): 0.8025329447557847,
    ("jobs", "banana"): 0.2524882110813336,
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def required_match(pattern: str, text: str) -> re.Match[str]:
    match = re.search(pattern, text, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"Could not locate embedded source block: {pattern}")
    return match


def read_subset(source: Path) -> tuple[list[str], bytes, dict]:
    text = source.read_text(encoding="utf-8")
    metadata_block = required_match(
        r"const SE_VECTOR_SOURCE\s*=\s*\((.*?)\)\s*const SE_VECTOR_WORDS",
        text,
    ).group(1)
    metadata = {}
    for name in (
        "model", "training", "source_url", "download_url", "license_url",
        "source_sha256", "source_md5", "subset_sha256", "encoding", "selection",
    ):
        quoted_value = required_match(
            rf"\b{name}\s*=\s*(\"(?:[^\"\\]|\\.)*\")", metadata_block
        ).group(1)
        metadata[name] = json.loads(quoted_value)
    for name in ("dimension", "word_count"):
        metadata[name] = int(
            required_match(rf"\b{name}\s*=\s*(\d+)", metadata_block).group(1)
        )

    words_block = required_match(
        r"const SE_VECTOR_WORDS\s*=\s*\[(.*?)\]\s*const SE_VECTOR_VALUES",
        text,
    ).group(1)
    words = [
        json.loads(match.group())
        for match in re.finditer(r'"(?:[^"\\]|\\.)*"', words_block)
    ]
    encoded = required_match(
        r'const SE_VECTOR_VALUES\s*=\s*let\s+encoded\s*=\s*raw"""(.*?)"""',
        text,
    ).group(1)
    raw = base64.b64decode("".join(encoded.split()), validate=True)

    if (metadata["word_count"], metadata["dimension"]) != (WORD_COUNT, DIMENSION):
        raise ValueError("Expected the 5,000-word, 50-dimensional course subset.")
    if len(words) != WORD_COUNT or len(set(words)) != WORD_COUNT:
        raise ValueError("The embedded vocabulary must contain 5,000 unique words.")
    if any(not word or any(char.isspace() for char in word) for word in words):
        raise ValueError("Word2vec text format requires nonempty whitespace-free words.")
    if any(word != word.lower() for word in words):
        raise ValueError("The course subset is expected to contain lowercase words.")
    if len(raw) != WORD_COUNT * DIMENSION * 4:
        raise ValueError("The embedded Float32 payload has an unexpected byte length.")
    if sha256(raw) != metadata["subset_sha256"]:
        raise ValueError("Embedded vector checksum does not match its source metadata.")
    return words, raw, metadata


def validate_vectors(words: list[str], raw: bytes) -> dict[str, float]:
    # Julia reshapes the flat buffer column-major to (50, 5000), then transposes.
    # Consequently, each consecutive group of 50 values is one word's row.
    # The embedded bytes explicitly use little-endian Float32.
    rows = list(struct.iter_unpack("<50f", raw))
    if len(rows) != len(words):
        raise ValueError("Vector count and vocabulary count differ.")
    norms = []
    for word, row in zip(words, rows):
        if not all(math.isfinite(value) for value in row):
            raise ValueError(f"Non-finite coordinate for {word!r}.")
        norm = math.sqrt(sum(value * value for value in row))
        if norm == 0:
            raise ValueError(f"Zero vector for {word!r}.")
        norms.append(norm)
    positions = {word: index for index, word in enumerate(words)}
    cosines = {}
    for (first, second), reference in REFERENCE_COSINES.items():
        if first not in positions or second not in positions:
            raise ValueError(f"Missing reference vocabulary: {first}, {second}.")
        i, j = positions[first], positions[second]
        cosine = sum(a * b for a, b in zip(rows[i], rows[j])) / (norms[i] * norms[j])
        if not math.isclose(cosine, reference, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Reference cosine differs for {first!r}, {second!r}.")
        cosines[f"{first} / {second}"] = cosine
    return cosines


def write_subset(output: Path, words: list[str], raw: bytes) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            prefix=".glove-subset-", suffix=".tmp",
            dir=output.parent, delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(f"{WORD_COUNT} {DIMENSION}\n")
            for word, row in zip(words, struct.iter_unpack("<50f", raw)):
                stream.write(word + " " + " ".join(format(value, ".9g") for value in row) + "\n")
        validate_text(temporary_path, words, raw)
        os.replace(temporary_path, output)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def validate_text(output: Path, expected_words: list[str], expected_raw: bytes) -> None:
    reconstructed = bytearray()
    observed_words = []
    with output.open(encoding="utf-8") as stream:
        if stream.readline().strip() != f"{WORD_COUNT} {DIMENSION}":
            raise ValueError("Unexpected word2vec text header.")
        for line_number, line in enumerate(stream, start=2):
            fields = line.split()
            if len(fields) != DIMENSION + 1:
                raise ValueError(f"Expected a word and 50 coordinates on line {line_number}.")
            observed_words.append(fields[0])
            values = [float(value) for value in fields[1:]]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite exported value on line {line_number}.")
            reconstructed.extend(struct.pack("<50f", *values))
    if observed_words != expected_words:
        raise ValueError("Exported word order differs from the embedded vocabulary.")
    if reconstructed != expected_raw:
        raise ValueError("Exported coordinates do not round-trip to identical Float32 bits.")


def main() -> None:
    script = Path(__file__).resolve()
    repo = script.parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path,
        default=repo / "meeting_slides" / "meeting_08" / "static_embeddings.jl",
        help="Julia notebook containing the embedded course subset.",
    )
    parser.add_argument(
        "--output", type=Path, default=script.with_name("glove_6b_50d_subset.txt"),
        help="Destination in word2vec text format.",
    )
    args = parser.parse_args()
    source, output = args.source.expanduser().resolve(), args.output.expanduser().resolve()
    if source == output:
        parser.error("Source and output must be different files.")
    words, raw, metadata = read_subset(source)
    cosines = validate_vectors(words, raw)
    write_subset(output, words, raw)
    report = {
        "output": str(output),
        "format": "word2vec text",
        "word_count": WORD_COUNT,
        "dimension": DIMENSION,
        "bytes": output.stat().st_size,
        "sha256": sha256(output.read_bytes()),
        "vector_payload_sha256": sha256(raw),
        "word_order_sha256": sha256(("\n".join(words) + "\n").encode("utf-8")),
        "validation": "finite nonzero vectors; unique words; exact Float32 bitwise round-trip",
        "reference_cosines": cosines,
        "source_metadata": metadata,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
