# Licences

The code in this repository is under the MIT licence (`LICENSE`). It is an independent implementation: the loop follows the
description in the SAG2 paper (arXiv 2610.22588) and contains none of its authors' code.

## Used, not included

| What | Licence | Where from |
| --- | --- | --- |
| Qwen3.5-4B and its MLX 4-bit conversion | Apache-2.0 | `mlx-community/Qwen3.5-4B-MLX-4bit` |
| Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B | Apache-2.0 | `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-Reranker-0.6B` |
| mammoth-1 (the judge's teacher) | MIT for Baseten's changes, Apache-2.0 base | Base Labs, Baseten |
| HippoRAG 2's question subsets and passages | the dataset card names no licence; downloaded, never redistributed here | `osunlp/HippoRAG_2` |
| MuSiQue | CC BY 4.0 | github.com/StonyBrookNLP/musique |
| 2WikiMultiHopQA | Apache-2.0 | github.com/Alab-NII/2wikimultihop |
| HotpotQA | CC BY-SA 4.0 | hotpotqa.github.io |
| LoCoMo | CC BY-NC 4.0 (non-commercial); downloaded, never redistributed here | github.com/snap-research/locomo |

The optional hosted judges (`run --hosted-judge`: Liquid's d1.3-ultra, Google's Gemini Decision 2) are under their providers' terms. No key and none of their
outputs are in this repository.

## The judge adapter (a release file, not in the repository)

`decision.safetensors` holds LoRA weights for Qwen3.5-4B, trained to give mammoth-1's probabilities on 1,805 questions with the passages retrieved for them.
The questions come from MuSiQue (CC BY 4.0), 2WikiMultiHopQA, HotpotQA (CC BY-SA 4.0), IIRC, SQuAD 2.0, QAConv, QuALITY, FriendsQA and PerLTQA.
**PerLTQA is CC BY-NC 4.0, so we release the adapter for non-commercial use only (CC BY-NC 4.0).** It contains no text of these datasets.

## Included, derived from the above

- `data/judge_reads_musique.jsonl.gz`: 1,000 questions of MuSiQue's training split (CC BY 4.0; Trivedi et al., 2022), the numbers of
  the events retrieved for them, and mammoth-1's probability for each event. No passage text.
- `data/*_ids.json`, `data/pools.json`: question ids and checksums.
- `heads/*.npz`: logistic-regression weights fitted on MuSiQue training questions.
- `results/recall/*`: per-question measures (question ids and numbers; for LoCoMo, a conversation's and a question's position in its file). The `hosted_*` files are recall measured against
  the benchmarks' labels, without the hosted judges' scores. `results/answers/*`: per-question verdicts of an external
  judge (Gemini Helium) and string matches; no questions, answers or model outputs.
- `assets/steering.npz`: two vectors of Qwen3.5-4B's hidden size, computed from its states on questions of MuSiQue, MMLU-Pro and MATH.
