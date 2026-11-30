"""Retrieval-augmented QA with citations, scored against SQuAD v2 gold paragraphs.

Usage (Kaggle T4):
    python rag.py --retrieval-only --out results/retrieval_gpu.json
    python rag.py --mode plain --out results/plain.json
    python rag.py --mode cite  --out results/cite.json
    python rag.py --mode cite --abstain-threshold 0.6 --out results/cite_thr.json
Add --device cpu to time retrieval on the CPU.
"""
import argparse
import json
import os
import time

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from citations import (CITE_PROMPT, PLAIN_PROMPT, best_scores, format_context, is_not_found,
                       parse_citations, strip_citations)
from data import load_squad


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def retrieve(args, chunks, questions):
    model = SentenceTransformer(args.embed_model, device=args.device)
    if args.fp16 and args.device == "cuda":
        model.half()
    texts = [c["text"] for c in chunks]
    model.encode(texts[:64], batch_size=args.embed_batch)  # warm-up
    sync(args.device)
    t0 = time.perf_counter()
    emb = model.encode(texts, batch_size=args.embed_batch, normalize_embeddings=True,
                       convert_to_numpy=True).astype(np.float32)
    sync(args.device)
    embed_s = time.perf_counter() - t0
    # bge models expect this instruction in front of queries (not in front of passages).
    prefix = "Represent this sentence for searching relevant passages: " if "bge" in args.embed_model else ""
    q_emb = model.encode([prefix + q["question"] for q in questions], batch_size=args.embed_batch,
                         normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    index = faiss.IndexFlatIP(emb.shape[1])  # cosine similarity on normalized vectors
    index.add(emb)
    t0 = time.perf_counter()
    scores, ids = index.search(q_emb, 10)
    search_ms = 1000 * (time.perf_counter() - t0) / len(questions)

    gold = np.array([q["gold"] for q in questions])[:, None]
    stats = {"chunks": len(chunks), "embed_s": round(embed_s, 3),
             "chunks_per_s": round(len(chunks) / embed_s, 1), "search_ms_per_query": round(search_ms, 4)}
    for k in (1, 3, 5, 10):
        stats[f"recall@{k}"] = round(float((ids[:, :k] == gold).any(1).mean()), 4)
    del model
    return scores, ids, stats


def generate(args, prompts):
    tok = AutoTokenizer.from_pretrained(args.llm, padding_side="left")
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    llm = AutoModelForCausalLM.from_pretrained(args.llm, dtype=dtype).to(args.device).eval()
    outs = []
    sync(args.device)
    t0 = time.perf_counter()
    for i in range(0, len(prompts), args.gen_batch):
        batch = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in prompts[i:i + args.gen_batch]]
        enc = tok(batch, return_tensors="pt", padding=True).to(args.device)
        with torch.no_grad():
            gen = llm.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                               pad_token_id=tok.pad_token_id or tok.eos_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    sync(args.device)
    return [o.strip() for o in outs], time.perf_counter() - t0


def score(args, chunks, questions, scores, ids, answers):
    rows, k = [], args.top_k
    for q, sc, idx, ans in zip(questions, scores, ids, answers):
        retrieved = [int(i) for i in idx[:k]]
        cited_n = parse_citations(ans, k) if args.mode == "cite" else []
        cited = [retrieved[n - 1] for n in cited_n]  # the source panel shows exactly these chunks
        abstained = is_not_found(ans)
        em, f1 = (0.0, 0.0)
        if q["answers"] and not abstained:
            em, f1 = best_scores(strip_citations(ans), q["answers"])
        rows.append({"id": q["id"], "question": q["question"], "answerable": bool(q["answers"]),
                     "gold": q["gold"], "retrieved": retrieved, "top1_score": round(float(sc[0]), 4),
                     "answer": ans, "abstained": abstained, "cited": cited, "em": em, "f1": f1})

    ans_rows = [r for r in rows if r["answerable"]]
    una_rows = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans_rows if not r["abstained"]]
    m = {
        "answerable_em": np.mean([r["em"] for r in ans_rows]),
        "answerable_f1": np.mean([r["f1"] for r in ans_rows]),
        "answerable_wrongly_abstained": np.mean([r["abstained"] for r in ans_rows]),
        "unanswerable_correctly_abstained": np.mean([r["abstained"] for r in una_rows]),
        # SQuAD v2 overall F1: an unanswerable question scores 1 if the system abstains.
        "overall_f1": np.mean([r["f1"] if r["answerable"] else float(r["abstained"]) for r in rows]),
    }
    if args.mode == "cite":
        cites = [c for r in answered for c in r["cited"]]
        m["answered_with_citation"] = np.mean([bool(r["cited"]) for r in answered]) if answered else 0
        m["citation_precision"] = np.mean([c == r["gold"] for r in answered for c in r["cited"]]) if cites else 0
        ok = [r for r in answered if r["gold"] in r["retrieved"]]
        m["gold_cited_when_retrieved"] = np.mean([r["gold"] in r["cited"] for r in ok]) if ok else 0
    return {key: round(float(v), 4) for key, v in m.items()}, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-questions", type=int, default=400, help="half answerable, half unanswerable")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fp16", action="store_true", help="FP16 embedding model (GPU only)")
    p.add_argument("--embed-batch", type=int, default=64)
    p.add_argument("--gen-batch", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--top-k", type=int, default=3, help="sources given to the model")
    p.add_argument("--mode", choices=["plain", "cite"], default="cite")
    p.add_argument("--abstain-threshold", type=float, default=None,
                   help="skip the LLM and answer NOT_FOUND when the top-1 similarity is below this")
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--out", default=None, help="JSON summary; per-question rows go next to it as .jsonl")
    args = p.parse_args()

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    chunks, questions = load_squad(args.n_questions, args.seed)
    scores, ids, rstats = retrieve(args, chunks, questions)
    result = {"args": vars(args), "device_name": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
              "retrieval": rstats}
    print(json.dumps(rstats, indent=1))

    if not args.retrieval_only:
        k, prompts, todo = args.top_k, [], []
        for i, (q, idx) in enumerate(zip(questions, ids)):
            if args.abstain_threshold is not None and scores[i][0] < args.abstain_threshold:
                continue
            ctx = format_context([chunks[j] for j in idx[:k]], numbered=args.mode == "cite")
            head = CITE_PROMPT if args.mode == "cite" else PLAIN_PROMPT
            prompts.append(f"{head}\n\nSources:\n{ctx}\n\nQuestion: {q['question']}")
            todo.append(i)
        outs, gen_s = generate(args, prompts) if prompts else ([], 0.0)
        answers = ["NOT_FOUND"] * len(questions)
        for i, o in zip(todo, outs):
            answers[i] = o
        metrics, rows = score(args, chunks, questions, scores, ids, answers)
        result["generation"] = {"llm_calls": len(prompts), "gen_s": round(gen_s, 2),
                                "questions_per_s": round(len(prompts) / gen_s, 2) if gen_s else None}
        result["metrics"] = metrics
        print(json.dumps(result["generation"] | metrics, indent=1))
        if args.out:
            with open(os.path.splitext(args.out)[0] + ".jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
