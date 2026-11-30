"""SQuAD v2 validation set as a small document collection with known answer sources.

Every paragraph becomes one chunk with metadata (article title, paragraph number),
the same role as (file name, page) in a document Q&A tool. Every question records
its gold paragraph, so retrieval and citations can be scored exactly. About half the
SQuAD v2 questions are unanswerable from their paragraph, which tests whether the
pipeline says "not found" instead of guessing.
"""
import random

import pandas as pd
from huggingface_hub import hf_hub_download

PARQUET = "squad_v2/validation-00000-of-00001.parquet"


def load_squad(n_questions, seed=0):
    path = hf_hub_download("rajpurkar/squad_v2", PARQUET, repo_type="dataset")
    df = pd.read_parquet(path)

    chunks, chunk_id, para_count = [], {}, {}
    for title, context in zip(df["title"], df["context"]):
        if context not in chunk_id:
            chunk_id[context] = len(chunks)
            para = para_count.get(title, 0)
            para_count[title] = para + 1
            chunks.append({"id": len(chunks), "title": title.replace("_", " "), "para": para, "text": context})

    questions = [{"id": r.id, "question": r.question, "gold": chunk_id[r.context],
                  "answers": [str(a) for a in r.answers["text"]]}
                 for r in df.itertuples()]
    # Same number of answerable and unanswerable questions, fixed by the seed.
    rng = random.Random(seed)
    answerable = [q for q in questions if q["answers"]]
    unanswerable = [q for q in questions if not q["answers"]]
    half = n_questions // 2
    sample = rng.sample(answerable, half) + rng.sample(unanswerable, n_questions - half)
    rng.shuffle(sample)
    return chunks, sample
