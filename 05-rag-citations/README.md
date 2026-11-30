# RAG with Citations: Measured, Not Eyeballed

A small retrieval-augmented question-answering pipeline that cites its sources, scored against questions whose answer source is known. The question it answers is a common real request: *"Our internal Q&A tool works, but users don't trust it because it shows no sources and sometimes guesses. Fix that."* Instead of judging a few answers by eye, every claim here is a number: does retrieval find the right passage, does the model cite the passage it actually used, and does it say "not found" when the answer is not there?

Status: code ready and checked on CPU; GPU runs pending (Kaggle Tesla T4).

## Setup

- **Documents** ([`data.py`](data.py)): the SQuAD v2 validation set as a document collection. Each of its 1,204 Wikipedia paragraphs is one chunk with metadata (article title, paragraph number), the same role as (file name, page) in a document Q&A tool. Each question records its gold paragraph, so retrieval and citations can be scored exactly.
- **Questions**: 400 by default, half answerable and half **unanswerable** (SQuAD v2 questions written against a paragraph that does not contain the answer), fixed by a seed. Unanswerable questions test whether the pipeline admits it cannot answer instead of guessing.
- **Retrieval** ([`rag.py`](rag.py)): `BAAI/bge-small-en-v1.5` embeddings (sentence-transformers), cosine similarity in a FAISS flat index, top-3 passages given to the model.
- **Generation**: `Qwen/Qwen2.5-1.5B-Instruct` (FP16 on GPU), greedy decoding, batched.
  - `plain` mode: passages pasted as one block, as in a typical first version.
  - `cite` mode: passages numbered `[1]..[3]` with title and paragraph; the model is asked to cite the numbers it used. Citations are parsed from the answer ([`citations.py`](citations.py)) and the "source panel" is exactly the cited chunks, so text and panel cannot disagree.
  - optional `--abstain-threshold`: skip the model and answer `NOT_FOUND` when the best retrieval score is low.

## Metrics

| Metric | Meaning |
|---|---|
| Recall@k | gold paragraph is among the top-k retrieved |
| Chunks/s, ms/query | embedding throughput and search latency (CPU vs GPU, FP32 vs FP16) |
| Answerable F1 / EM | SQuAD scoring of the answer text (citations stripped); an abstention scores 0 |
| Wrongly abstained | answerable questions answered `NOT_FOUND` |
| Unanswerable abstained | unanswerable questions correctly answered `NOT_FOUND` |
| Overall F1 | SQuAD v2 overall score: unanswerable questions score 1 when the system abstains |
| Answered with citation | answered questions that cite at least one valid source |
| Citation precision | cited sources that are the gold paragraph |
| Gold cited | when the gold paragraph was retrieved, how often it is cited |

Every run writes a JSON summary and a `.jsonl` with each question, the retrieved and cited chunks and the raw answer, so any number can be traced to individual answers. [`summarize.py`](summarize.py) turns the JSON files into the tables below.

## Experiments

| # | Question | Runs |
|---|---|---|
| 1 | How good is retrieval, and what does the GPU buy for embedding? | retrieval only: CPU, T4 FP32, T4 FP16 |
| 2 | Baseline: how well does a plain RAG prompt answer, and how often does it guess? | `plain` |
| 3 | Do numbered citations cost answer quality, and are the citations right? | `cite` |
| 4 | Can a retrieval-score threshold catch unanswerable questions before the model runs? | `cite` + threshold, chosen from the score distributions of run 3 |
| 5 | Does a larger model cite and abstain better? | `cite` with `Qwen2.5-3B-Instruct` |

## Predictions, written before measuring

1. Retrieval: recall@3 around 80%; the T4 embeds chunks 20–50x faster than the 2-vCPU host, and FP16 adds less than 2x on top because a 33M-parameter model is too small to keep the GPU busy.
2. `plain` answers most unanswerable questions anyway (it guesses), so its overall F1 is held down by the unanswerable half.
3. `cite` costs at most a few points of answerable F1 compared with `plain`; when the gold paragraph is retrieved, it is cited at least 80% of the time.
4. A retrieval-score threshold will **not** separate unanswerable questions well: SQuAD v2 unanswerable questions are written against the same paragraph, so the retriever finds a closely related passage and scores it high. Any threshold that catches many of them will also reject answerable questions. Abstention has to come from the model reading the passage.
5. The 3B model abstains correctly more often than the 1.5B model, at about half the questions per second.

## Checks done before the GPU runs

- Unit tests for the citation logic ([`test_citations.py`](test_citations.py)): parsing `[n]` and `[n, m]`, dropping numbers outside `1..k`, stripping citations before scoring, `NOT_FOUND` variants, SQuAD normalization and F1. `python -m pytest 05-rag-citations` → 6 passed.
- End-to-end on CPU with 12 questions and the smaller `Qwen2.5-0.5B-Instruct`: retrieval, batched generation, citation parsing, scoring and the per-question `.jsonl` all run. The 0.5B model is not usable for the study: in `cite` mode it answered `NOT_FOUND` to almost everything, and in `plain` mode it wrote full sentences and almost never abstained. That is why the GPU runs use 1.5B and 3B models. The check also found a bug (the output directory was created after the first file was written), now fixed. CPU numbers are not measurements.
- The same CPU check gave a first hint for prediction 4: top-1 retrieval scores of answerable and unanswerable questions overlap (12 questions only; the GPU run will measure it on 400).

## Run (Kaggle, GPU T4)

```bash
pip install faiss-cpu sentence-transformers
cd 05-rag-citations
python rag.py --retrieval-only --device cpu --out results/retrieval_cpu.json
python rag.py --retrieval-only --out results/retrieval_t4_fp32.json
python rag.py --retrieval-only --fp16 --out results/retrieval_t4_fp16.json
python rag.py --mode plain --out results/plain.json
python rag.py --mode cite --out results/cite.json
python summarize.py results/*.json     # read the top-1 score distributions, pick a threshold
python rag.py --mode cite --abstain-threshold <value> --out results/cite_threshold.json
python rag.py --mode cite --llm Qwen/Qwen2.5-3B-Instruct --out results/cite_3b.json
python summarize.py results/*.json
```

## Results

Filled in after the GPU runs.
