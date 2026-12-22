#!/bin/bash
# Runs the paper's experiments from the public data. One GPU job at a time; every step resumes where it stopped.
#   bash scripts/reproduce.sh STEP [STEP ...]
# Steps (times on an Apple M5 Pro, 24 GB):
#   pools       the five pools and their gold labels; compares them with the paper's (CPU, ~15 s)
#   heads       training candidates of the 145 training questions, then the five heads (four loops of 145 questions)
#   main        main results, the paired gain, the budget figure: SAG2's loop and the full system on three sets (6 x 2-2.5 h)
#   fixes       the head without the fixes and the fixes without the head, MuSiQue and 2Wiki (4 x 2-2.5 h)
#   embedder    no embedder, hybrid round 0, on the weighted 300 (5 x 40-60 min)
#   order       the weighted 300 with the passages in a random order (3 x 35-45 min); needs `embedder`
#   locomo      LoCoMo, 1,536 questions: SAG2's loop, the head without the embedder, the full system (3 x 1.5-2 h), the RAG
#               baseline's ranking (~20 min), the table
#   passages    whole passages as units: the weighted 300 (2 x 3-4 h) and all 1,000 (~10 h); needs `embedder` and `fixes`
#   answers     the reader on every cut and on RAG (~25 min per 1,000 questions, RAG's retrieval extra); needs `passages`, `fixes`
#   thinking    the thinking reader on the weighted 300 (2 x ~1.3 h); needs `answers`
#   checks      feature groups, training sizes, the pool's file order (CPU); needs `heads`, `main`
#   judge       trains the judge (~3.4 h on an RTX 4070 SUPER with MLX's CUDA build). The reads of the other sources are not in
#               this repository, so this trains on the MuSiQue half: a different judge from the paper's.
# Settings (environment): MODELS (models/), DATA (pools/), RUNS (runs/), JUDGE (the adapter), HEADS (heads/ or heads/order_free),
#   MUSIQUE_TRAIN (musique_ans_v1.0_train.jsonl), BENCHMARKS (a folder with HippoRAG 2's files and
#   locomo10.json; default: download), SHUFFLE (a seed: put the passages in a random order), LOOP_ARGS (more options for every loop; for a quick try, RUNS=runs/try LOOP_ARGS="--max-questions 3").
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 TRANSFORMERS_VERBOSITY=error
WB="${PYTHON:-python} -m which_bridges.cli"
MODELS=${MODELS:-models} DATA=${DATA:-pools} RUNS=${RUNS:-runs} HEADS=${HEADS:-heads}
JUDGE=${JUDGE:-$MODELS/judge/decision.safetensors}
LM=$MODELS/Qwen3.5-4B-MLX-4bit EMB=$MODELS/Qwen3-Embedding-0.6B RER=$MODELS/Qwen3-Reranker-0.6B
IDS=data/musique_weighted300_ids.json
FIXES="--live-units --seed-neighbors 1 --dedup"
ORDER=${SHUFFLE:+--shuffle-passages $SHUFFLE}

loop() {  # OUT SET UNITS(events|passages) [options]: one loop
  local out=$1 set=$2 pool=pool gold=gold emb=$DATA/$2/embeddings
  [ "$3" = passages ] && { pool=pool_passages; gold=gold_passages; emb=$DATA/$2/embeddings_passages; }
  shift 3
  echo "== $out"
  $WB run --pool $DATA/$set/$pool.npz --questions $DATA/$set/$gold.jsonl --model $LM --judge $JUDGE --embedder $EMB \
    --embeddings $emb --out $RUNS/$out.jsonl "$@" ${LOOP_ARGS:-}
}
pools() { $WB pools musique 2wiki hotpotqa locomo musique_train --model $LM --out $DATA ${BENCHMARKS:+--benchmarks $BENCHMARKS} \
  --musique-train ${MUSIQUE_TRAIN:?set it to musique_ans_v1.0_train.jsonl}; }
train_loop() { local name=$1 units=$2; shift 2; loop train_$name musique_train $units --only-ids data/musique_train_ids.json --dump-candidates $RUNS/cands_$name "$@"; }
fit() { local dump=$1 pool=$2 head=$3; shift 3
  $WB fit --dump $RUNS/cands_$dump --pool $DATA/musique_train/$pool.npz --position corpus --out $RUNS/heads/$head.npz "$@"
  $WB fit --dump $RUNS/cands_$dump --pool $DATA/musique_train/$pool.npz --position passage --out $RUNS/heads/order_free/$head.npz "$@"; }
heads() {
  train_loop full events $FIXES; fit full pool full
  train_loop events events --dedup; fit events pool events; fit events pool events_no_embedder --drop tq_cos,ts_max,ts_mean
  train_loop events_hybrid events --dedup --round0 hybrid; fit events_hybrid pool events_hybrid
  train_loop passages passages --dedup; fit passages pool_passages passages
  echo "new heads in $RUNS/heads; HEADS=$RUNS/heads uses them"
}
compare() { $WB compare --new $RUNS/$1.jsonl --base $RUNS/$2.jsonl --pool $DATA/$3/pool.npz --out $RUNS/tables/$1_vs_$2.md; }
save() { $WB recall $1=$RUNS/$1.jsonl:$DATA/$2/$3.npz --save $RUNS/recall; }
main() { for s in musique 2wiki hotpotqa; do
    loop ${s}_sag2 $s events $ORDER; loop ${s}_full $s events $FIXES --head $HEADS/full.npz $ORDER
    save ${s}_sag2 $s pool; save ${s}_full $s pool; compare ${s}_full ${s}_sag2 $s
    $WB budget ${s}_sag2=$RUNS/recall/${s}_sag2.json.gz ${s}_full=$RUNS/recall/${s}_full.json.gz
  done; }
fixes() { for s in musique 2wiki; do
    loop ${s}_fixes $s events $FIXES $ORDER; loop ${s}_head $s events --dedup --head $HEADS/events.npz $ORDER
    save ${s}_fixes $s pool; save ${s}_head $s pool
  done; }
embedder() {
  loop w300_sag2 musique events --only-ids $IDS $ORDER
  loop w300_head musique events --only-ids $IDS --dedup --head $HEADS/events.npz $ORDER
  loop w300_head_no_embedder musique events --only-ids $IDS --dedup --head $HEADS/events_no_embedder.npz $ORDER
  loop w300_hybrid_sag2 musique events --only-ids $IDS --round0 hybrid $ORDER
  loop w300_hybrid_head musique events --only-ids $IDS --round0 hybrid --dedup --head $HEADS/events_hybrid.npz $ORDER
  for r in w300_sag2 w300_head w300_head_no_embedder w300_hybrid_sag2 w300_hybrid_head; do save $r musique pool; done
}
order() {
  loop w300_shuffled_sag2 musique events --only-ids $IDS --shuffle-passages 0
  loop w300_shuffled_head musique events --only-ids $IDS --dedup --head heads/events.npz --shuffle-passages 0
  loop w300_shuffled_head_order_free musique events --only-ids $IDS --dedup --head heads/order_free/events.npz --shuffle-passages 0
  for r in w300_shuffled_sag2 w300_shuffled_head w300_shuffled_head_order_free; do save $r musique pool; done
  local R=$RUNS/recall
  $WB check-order --head $R/w300_head.json.gz --base $R/w300_sag2.json.gz --shuffled-head $R/w300_shuffled_head.json.gz --shuffled-base $R/w300_shuffled_sag2.json.gz
}
locomo() {
  loop locomo_sag2 locomo events $ORDER
  loop locomo_head_no_embedder locomo events --dedup --head $HEADS/events_no_embedder.npz $ORDER
  loop locomo_full locomo events $FIXES --head $HEADS/full.npz $ORDER
  [ -s $RUNS/locomo_rag.json ] || $WB locomo-rag --pool-dir $DATA/locomo ${BENCHMARKS:+--benchmarks $BENCHMARKS} --model $LM --embedder $EMB --reranker $RER --out $RUNS/locomo_rag.json
  $WB locomo --pool-dir $DATA/locomo --sag2 $RUNS/locomo_sag2.jsonl --no-embedder $RUNS/locomo_head_no_embedder.jsonl --full $RUNS/locomo_full.jsonl \
    --rag $RUNS/locomo_rag.json --save $RUNS/recall/locomo.json.gz
}
passages() {
  loop w300_passages_sag2 musique passages --only-ids $IDS $ORDER
  loop w300_passages_head musique passages --only-ids $IDS --dedup --head $HEADS/passages.npz $ORDER
  loop musique_passages_head musique passages --dedup --head $HEADS/passages.npz $ORDER
  for r in w300_passages_sag2 w300_passages_head musique_passages_head; do save $r musique pool_passages; done
}
cut() { local out=$1 loop=$2 rule=$3; shift 3; $WB select --loop $RUNS/$loop.jsonl --pool $DATA/musique/pool.npz --rule $rule --out $RUNS/selections/$out.json "$@"; }
answer() { local out=$1; shift; echo "== $out"; $WB read --pool-dir $DATA/musique --model $LM --out $RUNS/answers/$out.jsonl "$@"; }
answers() {
  local P="--unit-pool $DATA/musique/pool_passages.npz"
  cut 1k_5passages musique_passages_head p5 $P; cut 1k_5events musique_head k5
  cut w300_5passages w300_passages_head p5 $P; cut w300_5events w300_head k5; cut w300_600tokens w300_head b600
  cut w300_same_tokens w300_head bsel --budget-from $RUNS/selections/w300_5passages.json
  cut w300_sag2_5events w300_sag2 k5; cut w300_sag2_5passages w300_passages_sag2 p5 $P
  for x in 1k_5passages 1k_5events w300_5passages w300_5events w300_600tokens w300_same_tokens w300_sag2_5events w300_sag2_5passages; do
    answer $x --selection $RUNS/selections/$x.json; done
  [ -s $RUNS/selections/rag.json ] || $WB rag --pool-dir $DATA/musique --model $LM --embedder $EMB --reranker $RER --out $RUNS/selections/rag.json
  answer 1k_rag --excerpts $RUNS/selections/rag.json
  echo "string match is in the log above; for judged accuracy: which-bridges grade-export / grade-import (README)"
}
thinking() { for x in w300_5passages w300_same_tokens; do answer ${x}_thinking --selection $RUNS/selections/$x.json --think 2048 --steer assets/steering.npz; done; }
checks() {
  local A="--dump $RUNS/cands_full --pool $DATA/musique_train/pool.npz"
  $WB check-groups $A --position corpus --out $RUNS/tables/groups_corpus.md; $WB check-groups $A --position passage --out $RUNS/tables/groups_passage.md
  $WB check-layout $A --out $RUNS/tables/layout.md
  local F="" s; for s in musique 2wiki hotpotqa; do F="$F --found $DATA/$s:$RUNS/${s}_full.jsonl:$RUNS/${s}_sag2.jsonl"; done
  $WB check-pool-order $DATA/musique $DATA/2wiki $DATA/hotpotqa $DATA/musique_train $F --out $RUNS/tables/pool_order.md
}
judge() { $WB judge-train --reads data/judge_reads_musique.jsonl.gz $DATA/musique_train/pool.npz --model $LM --out $RUNS/judge; }
[ $# -gt 0 ] || { sed -n '2,/^set -eu/p' "$0"; exit 1; }
for step in "$@"; do case $step in pools|heads|main|fixes|embedder|order|locomo|passages|answers|thinking|checks|judge) $step;; *) echo "unknown step $step"; exit 1;; esac; done
