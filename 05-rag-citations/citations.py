"""Pure helpers for the RAG pipeline: numbered context, citation parsing, SQuAD scoring.

No model code here, so everything is unit-tested in test_citations.py.
"""
import collections
import re
import string

NOT_FOUND = "NOT_FOUND"

CITE_PROMPT = (
    "Answer the question using only the numbered sources below. "
    "Answer in as few words as possible, then cite the sources you used in square brackets, "
    "for example: Denver Broncos [2]. "
    f"If the sources do not contain the answer, reply exactly {NOT_FOUND}."
)
PLAIN_PROMPT = (
    "Answer the question using only the context below. Answer in as few words as possible. "
    f"If the context does not contain the answer, reply exactly {NOT_FOUND}."
)


def format_context(chunks, numbered=True):
    """chunks: list of dicts with title, para and text. Numbered as [1]..[k] in rank order."""
    if not numbered:
        return "\n\n".join(c["text"] for c in chunks)
    return "\n\n".join(f"[{i}] ({c['title']}, paragraph {c['para']})\n{c['text']}"
                       for i, c in enumerate(chunks, 1))


def parse_citations(answer, k):
    """Source numbers cited as [n] or [n, m], kept only if 1 <= n <= k, in first-seen order."""
    seen = []
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        for tok in group.split(","):
            tok = tok.strip()
            if tok.isdigit() and 1 <= int(tok) <= k and int(tok) not in seen:
                seen.append(int(tok))
    return seen


def strip_citations(answer):
    return re.sub(r"\s*\[[\d,\s]+\]", "", answer).strip()


def is_not_found(answer):
    return NOT_FOUND in answer.upper().replace(" ", "_")


# SQuAD v2 official normalization and scoring.
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(prediction, truth):
    p, t = normalize_answer(prediction).split(), normalize_answer(truth).split()
    common = collections.Counter(p) & collections.Counter(t)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(t)
    return 2 * precision * recall / (precision + recall)


def best_scores(prediction, truths):
    """(exact match, F1) against the best of several reference answers."""
    em = max(float(normalize_answer(prediction) == normalize_answer(t)) for t in truths)
    f1 = max(f1_score(prediction, t) for t in truths)
    return em, f1
