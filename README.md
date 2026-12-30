# Which Bridges to Follow?

Code for the paper *Which Bridges to Follow? Better Candidate Selection Fixes the Weak Step in Judged Multi-Hop Retrieval* (Alex Lerman).

In judged multi-hop retrieval, a small language model reads candidate passages, keeps the relevant ones and expands from their words to new
candidates. The weak step is choosing which of the new candidates the judge gets to read. This repository replaces that step of
[SAG2](https://arxiv.org/abs/2610.22588)'s loop: every candidate is ranked by several signals, either by a **logistic head of 56 weights** or,
with no training, by a **rank fusion of six signals**. The whole loop runs on a laptop with a local 4B judge.

Share of questions whose answer events for every hop fit in 600 tokens, after two rounds (1,000 questions a set):

| | MuSiQue | 2WikiMultiHopQA | HotpotQA |
| --- | --- | --- | --- |
| SAG2's loop, local judge | 58.0 | 79.3 | 92.9 |
| + head + fixes | **73.7** | **94.9** | **98.4** |
| difference (paired 95% interval) | +15.7 [13.1, 18.2] | +15.6 [13.2, 18.0] | +5.5 [4.1, 7.0] |

Most of the gain is the selection's, and most of that needs no training (same measure, without the two small fixes):

| in the place of SAG2's expansion | MuSiQue | 2WikiMultiHopQA |
| --- | --- | --- |
| SAG2's expansion | 58.0 | 79.3 |
| four signals fused, no training (`--head fusion:4`) | 68.0 | 85.7 |
| six signals fused, no training (`--head fusion:6`) | 71.9 | 92.8 |
| the trained head (`--head heads/events.npz`) | 72.6 | 93.4 |

The six signals are word activation, BM25, the cosine with the question and with the best seed, the distance to the nearest seed, and the judge's
score of the best seed. The last two were chosen on training questions.

On LoCoMo, long conversations it was never trained or tuned on, the full system finds all the evidence turns within 600 tokens for 56.0% of the
multi-hop questions, against 30.9% for SAG2's loop and 24.5% for hybrid RAG with a reranker.

> **Note: the order of the corpus.** The benchmarks' pools store each question's passages side by side, and the 4B judge reads its events in that
> order. With the passages of 300 MuSiQue questions shuffled, SAG2's loop loses 3.7 points [1.0, 6.3], while the head's gain over it holds: +18.3
> against +15.7. On 2WikiMultiHopQA the gain falls from +16.7 to +12.3; on HotpotQA it stays at +6.7. See [The order of the corpus](#the-order-of-the-corpus).

## Setup

Python 3.11 or newer, on a Mac with Apple silicon (or Linux with MLX's CUDA build; this repository has only been run on a Mac).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]" -c constraints.txt   # without -c: the newest versions
python -m pytest -q          # CPU, tiny random models, about a minute, no download
bash scripts/saved_tables.sh # the paper's tables from the saved per-question results: no model, no GPU
```

For the runs, download the models and build the pools:

```bash
hf download mlx-community/Qwen3.5-4B-MLX-4bit --local-dir models/Qwen3.5-4B-MLX-4bit
hf download Qwen/Qwen3-Embedding-0.6B --local-dir models/Qwen3-Embedding-0.6B
hf download Qwen/Qwen3-Reranker-0.6B --local-dir models/Qwen3-Reranker-0.6B      # only for the RAG baseline
MUSIQUE_TRAIN=path/to/musique_ans_v1.0_train.jsonl bash scripts/reproduce.sh pools
```

HippoRAG 2's question subsets and LoCoMo are downloaded at pinned revisions. LoCoMo is for non-commercial use only (CC BY-NC 4.0). MuSiQue's training file comes from
[its repository](https://github.com/StonyBrookNLP/musique) and is needed only to refit the head or train the judge. `pools` stops if a pool or its gold
labels differ from the paper's (`data/pools.json`).

### Large files, not in this repository

| File | Size | How to get it |
| --- | --- | --- |
| Judge adapter, `models/judge/decision.safetensors` + `decision.json` | 47 MB | *download link to come with the release*; sha256 `37c6894d461dca78bb14e16e278e73da2ee7c84c1cffe8bf3b32d79c8f3394d1` |
| Qwen3.5-4B, MLX 4-bit | 2.9 GB | above |
| Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B | 1.1 GB each | above |
| Event embeddings, `pools/*/embeddings*` | 17-72 MB a pool | made on first use |

The adapter cannot be rebuilt exactly from this repository: `judge-train` is the paper's training code, but of its reads only the MuSiQue
part is here (`data/judge_reads_musique.jsonl.gz`, 1,000 questions). The rest hold text of other datasets.

## Reproduce

`scripts/saved_tables.sh NAME` prints a table from the saved results; `scripts/reproduce.sh STEP` runs it again from the data. Every step resumes
where it stopped. Run one GPU job at a time.

| Paper | Saved | Rerun | Time |
| --- | --- | --- | --- |
| Main results; the gain, paired; budget figure | `main`, `gain`, `budget` | `main` | 6 loops, 2-2.5 h each |
| Two hosted judges | `hosted` | `hosted` (paid; see below) | 2 loops |
| Long conversations (LoCoMo) | `locomo` | `locomo` | 3 loops, 1.5-2 h each; RAG ~20 min |
| The head and the fixes | `fixes` | `fixes` (after `main`) | 4 loops, 2-2.5 h each |
| Selection without training | `fusion` | `fusion` (after `main`, `fixes`, `embedder`) | 4 loops, 2-2.5 h each; 4 of 300 questions |
| With and without an embedder | `embedder` | `embedder` | 5 loops of 300 questions, 40-60 min each |
| Events or passages | `passages` | `passages` (after `embedder`, `fixes`) | ~10 h for the 1,000 questions, 3-4 h for each 300 |
| Answers | `answers` | `answers` (after `passages`), then grade | ~25 min per 1,000 questions |
| The reader that thinks | `thinking` | `thinking` (after `answers`) | ~1.3 h for each of 2 runs |
| Expansion diagnosis, head weights | `head` | `heads` | 4 loops of 145 questions, then CPU |
| Feature groups, training size, other models, what position reads | `groups` | `checks` (after `heads`, `main`) | CPU |
| The passages in a random order | `order` | `order` (after `embedder`, `main`) | 8 loops of 300 questions, 35-45 min each |
| Judge training | - | `judge` (MuSiQue part only) | 3.4 h for the paper's judge |

Times are for an Apple M5 Pro with 24 GB, except the judge's training (RTX 4070 SUPER, 12 GB). A loop over events takes about 7.8 s a question and
4.3 GB at its peak; over whole passages 34.7 s and 12.4 GB.
On the M5 Pro, a short run of `judge-train` took about 2.5 s a step and 9.4 GB at its peak.

Loops, heads and the reader give the saved results again on an M5 Pro, question by question, also with sampled thinking. The RAG baseline does
not always: its saved answers on the weighted 300, and 400 of its 1,536 LoCoMo rankings, were made on another machine, and small numerical
differences reorder close chunks. The small neural network of `check-models` is sensitive to rounding: 92 hops here, 89 in the paper's table.

### Expected numbers

Recall in %, after two rounds:

| | R@1 | R@2 | R@5 | R@10 | AE@10 | every@600 |
| --- | --- | --- | --- | --- | --- | --- |
| MuSiQue, SAG2's loop | 36.43 | 62.61 | 80.12 | 84.53 | 66.30 | 58.0 |
| MuSiQue, + head + fixes | 36.52 | 65.00 | 85.03 | 90.75 | 78.60 | 73.7 |
| 2WikiMultiHopQA, SAG2's loop | 43.45 | 83.90 | 95.78 | 96.28 | 89.60 | 79.3 |
| 2WikiMultiHopQA, + head + fixes | 43.92 | 85.90 | 99.50 | 99.67 | 99.00 | 94.9 |
| HotpotQA, SAG2's loop | 48.35 | 91.85 | 97.90 | 98.55 | 97.20 | 92.9 |
| HotpotQA, + head + fixes | 48.45 | 93.55 | 99.20 | 99.60 | 99.30 | 98.4 |

LoCoMo, evidence turns, after two rounds:

| | multi-hop (282): R@5 | R@10 | every@600 | all (1,536): R@5 | R@10 | every@600 |
| --- | --- | --- | --- | --- | --- | --- |
| Hybrid RAG + reranker | 38.2 | 45.5 | 24.5 | 68.8 | 74.5 | 71.1 |
| BM25 + judge (round 0) | 34.6 | 38.9 | 16.3 | 67.3 | 69.3 | 64.1 |
| SAG2's loop | 45.8 | 52.1 | 30.9 | 73.3 | 76.2 | 71.7 |
| + head, no embedder, no fixes | 54.6 | 62.7 | 43.6 | 79.3 | 83.0 | 79.9 |
| + head + fixes | 58.9 | 70.0 | 56.0 | 84.1 | 87.8 | 86.1 |

Judged accuracy on MuSiQue (1,000 questions): 5 events 54.2, 5 passages 53.3, hybrid RAG + reranker 33.7 (its best 4 chunks alone, about as long as
5 events: 25.7). On the weighted 300: SAG2's loop 49.0, + head
55.7 (5 events each). `saved_tables.sh` prints the rest.

`every@600` (the paper's complete evidence at 600 tokens) is the share of questions whose answer events for every hop are among the top units up to 600 tokens. `R@k`, `AE@10` are SAG2's passage measures.
On LoCoMo all of them count a question's evidence turns, in units (events, or RAG's two-sentence chunks). `E0`, `J1`, `J2` are round 0 (BM25), one judged round and two.

A rerun on another GPU can differ in a few questions: the judge's logits and the embeddings are computed in low precision. The embedder's
question vectors also differ slightly between the CPU and the GPU (cosines by up to 0.006), so run the loop on the GPU.

### Grading answers

The paper's judge of answers is an outside model (Gemini Helium, high thinking level) that gets text files by hand; no API is called for it.
`which-bridges grade-export` writes a blind, shuffled request with hidden controls and repeats, `grade-import` checks the reply (it is refused when
fewer than 90% of its controls or repeats pass), and `grade-table` prints accuracy with paired intervals. Compare systems only within one round.

### A hosted judge

By default nothing leaves your machine. `run --hosted-judge MODEL` replaces the local judge with a paid decision model: `d1.3-ultra` (Liquid; key in
`LIQUID_API_KEY`) or `gemini-decision-2` (Google; key in `GEMINI_API_KEY`). **It sends the questions and the passages to that company.** `--max-usd`
stops a run before it could spend more (d1.3-ultra cost about $2.50 for a loop of 1,000 questions in December 2026; we used Gemini's free tier). The answers are cached beside the output, so a rerun costs nothing.

```bash
HOSTED_JUDGE=d1.3-ultra MAX_USD=10 bash scripts/reproduce.sh hosted
```

every@600 on MuSiQue's 1,000 questions, SAG2's loop and with the head: 60.8 and 80.7 with Gemini Decision 2, 60.2 and 81.5 with d1.3-ultra (4B judge: 58.0
and 72.6). `results/` holds the per-question recall of these runs, not the providers' outputs.

## The order of the corpus

The head's position features (`dt_seed`, `win1`-`win8`) measure how far a candidate is from a seed, over the whole pool. In a conversation or a long
document that is a fair signal; in the benchmarks' pools it partly says which passages belong to the same question. `reproduce.sh order` puts the passages,
kept whole, in one random order (`run --shuffle-passages 0`), for the judge's reading and the head's distances alike. every@600 on 300 questions a set (the
head alone on MuSiQue, the full system on the other two):

| | order | SAG2's loop | with the head | gain | change in the gain |
| --- | --- | --- | --- | --- | --- |
| MuSiQue | the benchmark's | 56.7 | 72.3 | +15.7 [10.7, 20.7] | |
| | random | 53.0 | 71.3 | +18.3 [13.3, 23.3] | +2.7 [-1.0, +6.7] |
| 2WikiMultiHopQA | the benchmark's | 78.3 | 95.0 | +16.7 [12.7, 21.3] | |
| | random | 79.3 | 91.7 | +12.3 [8.0, 17.0] | -4.3 [-7.7, -1.3] |
| HotpotQA | the benchmark's | 91.3 | 98.0 | +6.7 [3.7, 9.7] | |
| | random | 91.0 | 97.7 | +6.7 [3.7, 10.0] | +0.0 [-1.7, +1.7] |

SAG2's loop never uses the order, so any change in it comes from the judge. This is one random order a set. The four-signal fusion, which reads no distances,
reaches 68.3 on the shuffled MuSiQue questions; the six-signal one, which does, was not run on them.

`heads/order_free/*.npz` are the same heads refitted with position measured only inside the seed's own passage, which no order can change. On the shuffled
pool they do as well as the paper's (71.0 against 71.3). A head file says how it measures position (`position`: `corpus` or `passage`) and the loop reads it from there,
so any step runs with them, or in a random order, or both:

```bash
HEADS=heads/order_free SHUFFLE=0 RUNS=runs/order_free bash scripts/reproduce.sh main
```

## What is where

| | |
| --- | --- |
| `src/which_bridges/loop.py` | the judged loop: round 0, judge, expand, judge (`run`) |
| `words.py`, `features.py`, `head.py` | the word index and SAG2's expansion; the 28 features; the head, its fit and the untrained fusions |
| `judge.py`, `decision_mode.py`, `judge_train.py` | the 4B judge: a LoRA adapter that answers yes/no for many events in one pass, and its training |
| `hosted.py` | the optional client for a paid hosted judge |
| `measures.py`, `checks.py` | recall, paired comparisons, budgets; ablations, other models and corpus-order checks |
| `cuts.py`, `rag.py`, `reader.py`, `answer_judge.py` | what the reader gets, the RAG baseline, the reader, grading |
| `data.py`, `pool.py`, `text.py` | pools and gold labels from the public files |
| `locomo.py`, `dates.py` | LoCoMo: its pool, turn labels, RAG ranking and measures; relative dates resolved for RAG |
| `heads/`, `data/`, `results/`, `assets/` | fitted heads; ids and training reads; per-question results; the thinking reader's steering vectors |

`which-bridges --help` lists all commands.

## Licence

MIT for the code (`LICENSE`). Data and models keep their own licences: see [NOTICE.md](NOTICE.md).
