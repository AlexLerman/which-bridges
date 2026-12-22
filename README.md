# Which Bridges to Follow?

Code for the paper *Which Bridges to Follow?* (Alex Lerman). In judged multi-hop retrieval, a small language model reads candidate
passages, keeps the relevant ones and expands from their words to new candidates. This repository replaces the expansion
rule of [SAG2](https://arxiv.org/abs/2610.22588)'s loop with a **logistic head of 56 weights** that ranks every candidate, and runs the
whole loop on a laptop with a local 4B judge.

Share of questions whose answer events for every hop fit in 600 tokens, after two rounds (1,000 questions a set):

| | MuSiQue | 2WikiMultiHopQA | HotpotQA |
| --- | --- | --- | --- |
| SAG2's loop, local judge | 58.0 | 79.3 | 92.9 |
| + head + fixes | **73.7** | **94.9** | **98.4** |
| difference (paired 95% interval) | +15.7 [13.1, 18.2] | +15.6 [13.2, 18.0] | +5.5 [4.1, 7.0] |

> **Known issue: these numbers include help from the pools' file order.** The benchmarks' pools store each question's passages side
> by side, and the paper's head measures distances in that order (`dt_seed`, `win1`-`win8`). On the training questions, the head
> without that information still beats the loop, by less: see [Order-free heads](#order-free-heads). The test runs with it are not in yet,
> so there is no tagged release.

## Setup

Python 3.11 or newer, on a Mac with Apple silicon (or Linux with MLX's CUDA build).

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

HippoRAG 2's question subsets are downloaded at a pinned revision. MuSiQue's training file comes from
[its repository](https://github.com/StonyBrookNLP/musique) and is needed only to refit the head or train the judge. `pools` stops if a pool or its gold
labels differ from the paper's (`data/pools.json`).

### Large files, not in this repository

| File | Size | How to get it |
| --- | --- | --- |
| Judge adapter, `models/judge/decision.safetensors` + `decision.json` | 47 MB | *download link to come with the release*; sha256 `37c6894d461dca78bb14e16e278e73da2ee7c84c1cffe8bf3b32d79c8f3394d1` |
| Qwen3.5-4B, MLX 4-bit | 2.9 GB | above |
| Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B | 1.1 GB each | above |
| Event embeddings, `pools/*/embeddings*` | 23-72 MB a pool | made on first use |

The adapter cannot be rebuilt exactly from this repository: `judge-train` is the paper's training code, but of its reads only the MuSiQue
part is here (`data/judge_reads_musique.jsonl.gz`, 1,000 questions). The rest hold text of other datasets.

## Reproduce

`scripts/saved_tables.sh NAME` prints a table from the saved results; `scripts/reproduce.sh STEP` runs it again from the data. Every step resumes
where it stopped. Run one GPU job at a time.

| Paper | Saved | Rerun | Time |
| --- | --- | --- | --- |
| Main results; the gain, paired; budget figure | `main`, `gain`, `budget` | `main` | 6 loops, 2-2.5 h each |
| The head and the fixes | `fixes` | `fixes` (after `main`) | 4 loops, 2-2.5 h each |
| With and without an embedder | `embedder` | `embedder` | 5 loops of 300 questions, 40-60 min each |
| Events or passages | `passages` | `passages` (after `embedder`, `fixes`) | ~10 h for the 1,000 questions, 3-4 h for each 300 |
| Answers | `answers` | `answers` (after `passages`), then grade | ~25 min per 1,000 questions |
| The reader that thinks | `thinking` | `thinking` (after `answers`) | ~1.3 h for each of 2 runs |
| Expansion diagnosis, head weights | `head` | `heads` | 4 loops of 145 questions, then CPU |
| Feature groups, training size, file order | `groups` | `checks` (after `heads`, `main`) | CPU |
| Judge training | - | `judge` (MuSiQue part only) | 3.4 h for the paper's judge |

Times are for an Apple M5 Pro with 24 GB, except the judge's training (RTX 4070 SUPER, 12 GB). A loop over events takes about 7.8 s a question and
4.3 GB at its peak; over whole passages 34.7 s and 12.4 GB.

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

Judged accuracy on MuSiQue (1,000 questions): 5 passages 53.2, 5 events 53.6, hybrid RAG + reranker 33.8. On the weighted 300: SAG2's loop 49.0, + head
55.7 (5 events each). `saved_tables.sh` prints the rest.

`every@600` (the paper's complete evidence at 600 tokens) is the share of questions whose answer events for every hop are among the top units up to 600 tokens. `R@k`, `AE@10` are SAG2's passage measures. `E0`, `J1`, `J2` are round 0 (BM25), one judged round and two.

A rerun on another GPU can differ in a few questions: the judge's logits and the embeddings are computed in low precision. The embedder's
question vectors also differ slightly between the CPU and the GPU (cosines by up to 0.006), so run the loop on the GPU.

### Grading answers

The paper's judge is an outside model (Gemini Helium, high thinking level) that gets text files by hand; no API is called here.
`which-bridges grade-export` writes a blind, shuffled request with hidden controls and repeats, `grade-import` checks the reply (it is refused when
fewer than 90% of its controls or repeats pass), and `grade-table` prints accuracy with paired intervals. Compare systems only within one round.

## Order-free heads

A head file says how its position features are measured (`position`): `corpus` is distance in the pool's file order (the paper's heads, `heads/*.npz`),
`passage` is distance inside the seed's own passage only (`heads/order_free/*.npz`, the same training data and settings). The loop reads it from the file,
so changing the head changes everything:

```bash
HEADS=heads/order_free RUNS=runs/order_free bash scripts/reproduce.sh main
```

`SHUFFLE=0` also puts the passages in a random order (whole passages, seed 0), which changes the order the judge reads in.
On the 145 training questions (out of fold; round 1, 134 open hops), SAG2's expansion hands the judge 60, the paper's head 104 and the order-free head 91.

To put new results in this repository: `reproduce.sh` writes per-question measures to `$RUNS/recall`; copy them over the files of the same name in
`results/recall/`, copy the heads to `heads/`, and update the two tables above.

## What is where

| | |
| --- | --- |
| `src/which_bridges/loop.py` | the judged loop: round 0, judge, expand, judge (`run`) |
| `words.py`, `features.py`, `head.py` | the word index and SAG2's expansion; the 28 features; the head and its fit |
| `judge.py`, `decision_mode.py`, `judge_train.py` | the 4B judge: a LoRA adapter that answers yes/no for many events in one pass, and its training |
| `measures.py`, `checks.py` | recall, paired comparisons, budgets; ablations and file-order checks |
| `cuts.py`, `rag.py`, `reader.py`, `answer_judge.py` | what the reader gets, the RAG baseline, the reader, grading |
| `data.py`, `pool.py`, `text.py` | pools and gold labels from the public files |
| `heads/`, `data/`, `results/`, `assets/` | fitted heads; ids and training reads; per-question results; the thinking reader's steering vectors |

`which-bridges --help` lists all commands.

## Licence

MIT for the code (`LICENSE`). Data and models keep their own licences: see [NOTICE.md](NOTICE.md).
