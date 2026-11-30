"""Print Markdown tables from the JSON results written by rag.py.

Usage: python summarize.py results/*.json
For each QA run it also prints the top-1 retrieval score of answerable vs unanswerable
questions (from the .jsonl next to it), which shows whether a score threshold can
separate them.
"""
import json
import os
import sys

import numpy as np


def main(paths):
    runs = [(os.path.basename(p), json.load(open(p))) for p in sorted(paths)]
    print("| Run | Device | Precision | Chunks/s | Search ms/query | Recall@1 | @3 | @5 | @10 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, r in runs:
        s, a = r["retrieval"], r["args"]
        prec = "FP16" if a["fp16"] and a["device"] == "cuda" else "FP32"
        print(f"| {name} | {r['device_name']} | {prec} | {s['chunks_per_s']:,} | {s['search_ms_per_query']} | "
              f"{s['recall@1']} | {s['recall@3']} | {s['recall@5']} | {s['recall@10']} |")

    qa = [(n, r) for n, r in runs if "metrics" in r]
    if not qa:
        return
    print("\n| Run | LLM | Mode | Threshold | Answerable F1 | EM | Wrongly abstained | Unanswerable abstained "
          "| Overall F1 | Answered with citation | Citation precision | Gold cited | Questions/s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, r in qa:
        m, a = r["metrics"], r["args"]
        pct = lambda key: f"{100 * m[key]:.1f}%" if key in m else "—"
        print(f"| {name} | {a['llm'].split('/')[-1]} | {a['mode']} | {a['abstain_threshold'] or '—'} | "
              f"{100 * m['answerable_f1']:.1f} | {100 * m['answerable_em']:.1f} | {pct('answerable_wrongly_abstained')} | "
              f"{pct('unanswerable_correctly_abstained')} | {100 * m['overall_f1']:.1f} | {pct('answered_with_citation')} | "
              f"{pct('citation_precision')} | {pct('gold_cited_when_retrieved')} | {r['generation']['questions_per_s']} |")

    name, r = qa[0]
    rows = [json.loads(line) for line in open(os.path.splitext(os.path.join(os.path.dirname(paths[0]), name))[0] + ".jsonl")]
    for label, flag in (("answerable", True), ("unanswerable", False)):
        s = np.array([x["top1_score"] for x in rows if x["answerable"] == flag])
        print(f"\nTop-1 score, {label}: mean {s.mean():.3f}, 10th–90th percentile {np.percentile(s, 10):.3f}–{np.percentile(s, 90):.3f}", end="")
    print()


if __name__ == "__main__":
    main(sys.argv[1:])
