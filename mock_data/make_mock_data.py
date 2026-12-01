"""Build synthetic mock corpora for developing and testing the probe builder.

No download: each corpus is random text written in the same parquet layout
the pipeline's inputs use, with a document-length distribution shaped like
the real corpus it stands in for (number of documents, mean and maximum
length). Useful for exercising `curation-energy make-probes` (sampling,
packing, balancing) locally; not for measurements, since runtime depends on
real text.

    mock_data/<corpus>/<corpus>_0001.parquet ... _000N.parquet

Properties the probe builder has to cope with are reproduced on purpose:
the text column is not first, some texts are empty or null, text contains
non-ASCII characters (so len(text) != bytes), and `id` is constant within a
file (not a per-document key).

Usage:
    python mock_data/make_mock_data.py [--out-dir DIR] [--scale 1.0] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

N_FILES = 4

# corpus -> (documents, mean chars per document, max chars, log-normal sigma,
#            position of the text column). Shapes follow the real corpora.
CORPORA = {
    "stories":    (33725,   1_483,     7_552, 1.0, 5),
    "code":     (12045,   4_152,   346_327, 1.6, 4),
    "scientific":   (  966,  51_772,   304_911, 0.8, 3),
    "parliament_eu": (  256, 363_449,   868_323, 0.6, 1),
    "books":      (  156, 925_782, 3_760_830, 1.4, 4),
    "natural_history":     ( 1032,  48_479, 1_247_820, 1.8, 2),
    "court_rulings":   ( 4009,  12_475,   346_679, 1.2, 3),
    "parliament_national":   ( 1656,  30_258, 5_898_669, 1.9, 2),
    "gov_documents":        (21049,   2_375,    62_353, 0.9, 3),
}

# Mixed-script vocabulary: ASCII words plus accented letters, ligatures and
# symbols that change under Unicode normalisation.
WORDS = ("the of and to in is that on data model energy run text corpus page record "
         "café naïve coöperate ĳ straße ﬁle ½ Ångström façade über résumé — € ’").split()


def text_buffer(n_chars: int, rng: np.random.Generator) -> str:
    """One long random text to slice documents from (fast for millions of chars)."""
    words = rng.choice(np.array(WORDS, dtype=object), size=n_chars // 4 + 1)
    return " ".join(words)[:n_chars]


def doc_lengths(n_docs, mean, max_len, sigma, rng) -> np.ndarray:
    mu = np.log(mean) - sigma**2 / 2
    return np.clip(rng.lognormal(mu, sigma, n_docs), 1, max_len).astype(int)


def build_corpus(name, spec, out_dir: Path, scale: float, rng) -> dict:
    n_docs, mean, max_len, sigma, text_pos = spec
    n_docs = max(8 * N_FILES, int(n_docs * scale))
    lengths = doc_lengths(n_docs, mean, max_len, sigma, rng)
    buf = text_buffer(int(min(lengths.sum(), 20_000_000) + max_len + 1), rng)
    starts = rng.integers(0, len(buf) - lengths, size=n_docs)
    texts = [buf[s:s + n] for s, n in zip(starts, lengths)]
    r = rng.random(n_docs)
    texts = [None if x < 0.002 else "" if x < 0.01 else t for x, t in zip(r, texts)]

    corpus_out = out_dir / name
    corpus_out.mkdir(parents=True, exist_ok=True)
    for old in corpus_out.glob("*.parquet"):
        old.unlink()
    other = ["source", "language", "license", "n_char", "avg_word_length", "title"]
    columns = other[:text_pos] + ["text"] + other[text_pos:]
    per_file = -(-n_docs // N_FILES)
    total = 0
    for i in range(N_FILES):
        part = texts[i * per_file:(i + 1) * per_file]
        n = len(part)
        values = {
            "id": [f"{name}_{i + 1:04d}"] * n,
            "source": [name] * n, "language": ["und"] * n, "license": ["synthetic"] * n,
            "n_char": [len(t) if t else 0 for t in part],
            "avg_word_length": rng.uniform(3, 8, n).round(2).tolist(),
            "title": [f"doc {i * per_file + j}" for j in range(n)],
            "text": part,
        }
        total += sum(values["n_char"])
        pq.write_table(pa.table({c: values[c] for c in ["id", *columns]}),
                       corpus_out / f"{name}_{i + 1:04d}.parquet", compression="zstd")
    (corpus_out / "ALL_PARQUET_FILES_VALID").touch()
    return {"corpus": name, "n_docs": n_docs, "total_chars": total,
            "mean_chars": total / n_docs, "max_chars": int(lengths.max()), "columns": ["id", *columns]}


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=here)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every corpus's document count")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    manifest = []
    for name, spec in CORPORA.items():
        info = build_corpus(name, spec, args.out_dir, args.scale, rng)
        print(f"{name:14s} {info['n_docs']:7d} docs {info['total_chars']:>12,d} chars max_doc={info['max_chars']:,d}")
        manifest.append(info)
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
