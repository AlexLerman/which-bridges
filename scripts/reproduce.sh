#!/bin/bash
# Runs the paper's experiments from the public data. One GPU job at a time; every step resumes where it stopped.
#
#   bash scripts/reproduce.sh STEP [STEP ...]
#
# Steps (times on an Apple M5 Pro, 24 GB):
#   pools      the five pools and their gold labels; compares them with the paper's (CPU, ~15 s)
#   heads      training candidates of the 145 training questions, then the five heads (four loops of 145 questions)
#   main       main results, the paired gain, the budget figure: our SAG2 loop and the full system on three sets
#              (6 x 2-2.5 h)
#   fixes      the head without the fixes and the fixes without the head, MuSiQue and 2Wiki (4 x 2-2.5 h)
#   embedder   no embedder, hybrid round 0, on the weighted 300 (5 x 40-60 min)
#   fusion     untrained rank fusions in the head's place: 4 and 6 signals on MuSiQue and 2Wiki (4 x 2-2.5 h), four
#              on the weighted 300 (4 x 40-60 min); needs `main`, `fixes`, `embedder`
#   order      the weighted 300, and 300 questions each of 2Wiki and HotpotQA, with the passages in a random order
#              (8 x 35-45 min); needs `embedder`, `main`
#   hosted     MuSiQue with a paid judge, our SAG2 loop and the head; sends questions and passages to that company
#   locomo     LoCoMo, 1,536 questions: our SAG2 loop, the head without the embedder, the full system (3 x 1.5-2 h),
#              the RAG baseline's ranking (~20 min), the table
#   passages   whole passages as units: the weighted 300 (2 x 3-4 h) and all 1,000 (~10 h)
#   answers    the reader on every cut and on RAG (~25 min per 1,000 questions, RAG's retrieval extra); needs
#              `passages`, `fixes`, `embedder`
#   thinking   the thinking reader on the weighted 300 (2 x ~1.3 h); needs `answers`
#   checks     feature groups, training sizes, other models, the pool's file order (CPU); needs `heads`, `main`
#   judge      trains the judge (~3.4 h on an RTX 4070 SUPER with MLX's CUDA build). The reads of the other sources are
#              not in this repository, so this trains on the MuSiQue half: a different judge from the paper's.
#
# Settings (environment):
#   MODELS, DATA, RUNS   folders; default models/, pools/, runs/
#   JUDGE                the judge adapter; default MODELS/judge/decision.safetensors
#   HEADS                heads/ (default) or heads/order_free
#   MUSIQUE_TRAIN        musique_ans_v1.0_train.jsonl (`pools`)
#   BENCHMARKS           a folder with HippoRAG 2's files and locomo10.json; default: download them
#   SHUFFLE              a seed: put the passages in a random order
#   HOSTED_JUDGE         `hosted`: d1.3-ultra (key in LIQUID_API_KEY) or gemini-decision-2 (key in GEMINI_API_KEY)
#   MAX_USD              `hosted`: a cap on each loop's cost
#   LOOP_ARGS            more options for every loop; for a quick try: RUNS=runs/try LOOP_ARGS="--max-questions 3"
# Paths must not contain spaces.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 TRANSFORMERS_VERBOSITY=error

WB="${PYTHON:-python} -m which_bridges.cli"
MODELS=${MODELS:-models}
DATA=${DATA:-pools}
RUNS=${RUNS:-runs}
HEADS=${HEADS:-heads}
JUDGE=${JUDGE:-$MODELS/judge/decision.safetensors}
LM=$MODELS/Qwen3.5-4B-MLX-4bit
EMB=$MODELS/Qwen3-Embedding-0.6B
RER=$MODELS/Qwen3-Reranker-0.6B
IDS=data/musique_weighted300_ids.json
FIXES="--live-units --seed-neighbors 1 --dedup"
ORDER=${SHUFFLE:+--shuffle-passages $SHUFFLE}

# --- building blocks ---------------------------------------------------------------------------------------------------

loop() {  # OUT SET UNITS(events|passages) [options]: one loop over a set's questions
  local out=$1 set=$2 units=$3
  local pool=pool gold=gold emb=$DATA/$set/embeddings
  shift 3
  if [ "$units" = passages ]; then
    pool=pool_passages gold=gold_passages emb=$DATA/$set/embeddings_passages
  fi
  echo "== $out"
  $WB run --pool $DATA/$set/$pool.npz --questions $DATA/$set/$gold.jsonl --model $LM \
    ${JUDGE_ARGS:---judge $JUDGE} --embedder $EMB --embeddings $emb --out $RUNS/$out.jsonl "$@" ${LOOP_ARGS:-}
}

train_loop() {  # NAME UNITS [options]: a loop over the training questions that keeps its candidates
  local name=$1 units=$2
  shift 2
  loop train_$name musique_train $units --only-ids data/musique_train_ids.json --dump-candidates $RUNS/cands_$name "$@"
}

fit() {  # CANDIDATES POOL HEAD [options]: the head on the pool's file order, and the order-free one
  local candidates=$1 pool=$2 head=$3
  shift 3
  $WB fit --dump $RUNS/cands_$candidates --pool $DATA/musique_train/$pool.npz --position corpus \
    --out $RUNS/heads/$head.npz "$@"
  $WB fit --dump $RUNS/cands_$candidates --pool $DATA/musique_train/$pool.npz --position passage \
    --out $RUNS/heads/order_free/$head.npz "$@"
}

save() {  # RUN SET POOL: a loop's recall, printed and kept per question
  $WB recall $1=$RUNS/$1.jsonl:$DATA/$2/$3.npz --save $RUNS/recall
}

compare() {  # NEW BASE SET
  $WB compare --new $RUNS/$1.jsonl --base $RUNS/$2.jsonl --pool $DATA/$3/pool.npz --out $RUNS/tables/$1_vs_$2.md
}

share() {  # FUSION HEAD BASE: the fusion's share of the head's gain
  $WB share --base $RUNS/recall/$3.json.gz --head $RUNS/recall/$2.json.gz --fusion $RUNS/recall/$1.json.gz
}

check_order() {  # HEAD BASE SHUFFLED_HEAD SHUFFLED_BASE
  local r=$RUNS/recall
  $WB check-order --head $r/$1.json.gz --base $r/$2.json.gz --shuffled-head $r/$3.json.gz --shuffled-base $r/$4.json.gz
}

cut() {  # OUT LOOP RULE [options]: what the reader gets from a loop
  local out=$1 loop=$2 rule=$3
  shift 3
  $WB select --loop $RUNS/$loop.jsonl --pool $DATA/musique/pool.npz --rule $rule --out $RUNS/selections/$out.json "$@"
}

answer() {  # OUT [options]
  local out=$1
  shift
  echo "== $out"
  $WB read --pool-dir $DATA/musique --model $LM --out $RUNS/answers/$out.jsonl "$@"
}

# --- steps -------------------------------------------------------------------------------------------------------------

pools() {
  $WB pools musique 2wiki hotpotqa locomo musique_train --model $LM --out $DATA ${BENCHMARKS:+--benchmarks $BENCHMARKS} \
    --musique-train ${MUSIQUE_TRAIN:?set it to musique_ans_v1.0_train.jsonl}
}

heads() {
  train_loop full events $FIXES
  fit full pool full
  train_loop events events --dedup
  fit events pool events
  fit events pool events_no_embedder --drop tq_cos,ts_max,ts_mean
  train_loop events_hybrid events --dedup --round0 hybrid
  fit events_hybrid pool events_hybrid
  train_loop passages passages --dedup
  fit passages pool_passages passages
  echo "new heads in $RUNS/heads; HEADS=$RUNS/heads uses them"
}

main() {
  local s
  for s in musique 2wiki hotpotqa; do
    loop ${s}_sag2 $s events $ORDER
    loop ${s}_full $s events $FIXES --head $HEADS/full.npz $ORDER
    save ${s}_sag2 $s pool
    save ${s}_full $s pool
    compare ${s}_full ${s}_sag2 $s
    $WB budget ${s}_sag2=$RUNS/recall/${s}_sag2.json.gz ${s}_full=$RUNS/recall/${s}_full.json.gz
  done
}

fixes() {
  local s
  for s in musique 2wiki; do
    loop ${s}_fixes $s events $FIXES $ORDER
    loop ${s}_head $s events --dedup --head $HEADS/events.npz $ORDER
    save ${s}_fixes $s pool
    save ${s}_head $s pool
  done
}

embedder() {
  local r
  loop w300_sag2 musique events --only-ids $IDS $ORDER
  loop w300_head musique events --only-ids $IDS --dedup --head $HEADS/events.npz $ORDER
  loop w300_head_no_embedder musique events --only-ids $IDS --dedup --head $HEADS/events_no_embedder.npz $ORDER
  loop w300_hybrid_sag2 musique events --only-ids $IDS --round0 hybrid $ORDER
  loop w300_hybrid_head musique events --only-ids $IDS --round0 hybrid --dedup --head $HEADS/events_hybrid.npz $ORDER
  for r in w300_sag2 w300_head w300_head_no_embedder w300_hybrid_sag2 w300_hybrid_head; do
    save $r musique pool
  done
}

fusion() {
  local s n
  for s in musique 2wiki; do
    for n in 4 6; do
      loop ${s}_fusion$n $s events --dedup --head fusion:$n $ORDER
      save ${s}_fusion$n $s pool
      share ${s}_fusion$n ${s}_head ${s}_sag2
    done
  done
  for n in 4 6 words no_embedder; do
    loop w300_fusion_$n musique events --only-ids $IDS --dedup --head fusion:$n $ORDER
    save w300_fusion_$n musique pool
  done
  for n in 4 6; do
    share w300_fusion_$n w300_head w300_sag2
  done
  for n in words no_embedder; do
    share w300_fusion_$n w300_head_no_embedder w300_sag2
  done
}

order() {  # always the paper's heads: the question is what they lose
  local r s
  local shuffled="--only-ids $IDS --shuffle-passages 0"
  loop w300_shuffled_sag2 musique events $shuffled
  loop w300_shuffled_head musique events $shuffled --dedup --head heads/events.npz
  loop w300_shuffled_head_order_free musique events $shuffled --dedup --head heads/order_free/events.npz
  loop w300_shuffled_fusion4 musique events $shuffled --dedup --head fusion:4
  for r in w300_shuffled_sag2 w300_shuffled_head w300_shuffled_head_order_free w300_shuffled_fusion4; do
    save $r musique pool
  done
  for s in 2wiki hotpotqa; do
    shuffled="--only-ids data/${s}_300_ids.json --shuffle-passages 0"
    loop ${s}300_shuffled_sag2 $s events $shuffled
    loop ${s}300_shuffled_full $s events $shuffled $FIXES --head heads/full.npz
    save ${s}300_shuffled_sag2 $s pool
    save ${s}300_shuffled_full $s pool
    check_order ${s}_full ${s}_sag2 ${s}300_shuffled_full ${s}300_shuffled_sag2
  done
  check_order w300_head w300_sag2 w300_shuffled_head w300_shuffled_sag2
}

hosted() {
  local judge=${HOSTED_JUDGE:?set it to the model, e.g. d1.3-ultra}
  local JUDGE_ARGS="--hosted-judge $judge ${MAX_USD:+--max-usd $MAX_USD}"  # read by loop()
  loop hosted_${judge}_sag2 musique events $ORDER
  loop hosted_${judge}_head musique events --dedup --head $HEADS/events.npz $ORDER
  save hosted_${judge}_sag2 musique pool
  save hosted_${judge}_head musique pool
  compare hosted_${judge}_head hosted_${judge}_sag2 musique
}

locomo() {
  loop locomo_sag2 locomo events $ORDER
  loop locomo_head_no_embedder locomo events --dedup --head $HEADS/events_no_embedder.npz $ORDER
  loop locomo_full locomo events $FIXES --head $HEADS/full.npz $ORDER
  if [ ! -s $RUNS/locomo_rag.json ]; then
    $WB locomo-rag --pool-dir $DATA/locomo ${BENCHMARKS:+--benchmarks $BENCHMARKS} --model $LM --embedder $EMB \
      --reranker $RER --out $RUNS/locomo_rag.json
  fi
  $WB locomo --pool-dir $DATA/locomo --sag2 $RUNS/locomo_sag2.jsonl --no-embedder $RUNS/locomo_head_no_embedder.jsonl \
    --full $RUNS/locomo_full.jsonl --rag $RUNS/locomo_rag.json --save $RUNS/recall/locomo.json.gz
}

passages() {
  local r
  loop w300_passages_sag2 musique passages --only-ids $IDS $ORDER
  loop w300_passages_head musique passages --only-ids $IDS --dedup --head $HEADS/passages.npz $ORDER
  loop musique_passages_head musique passages --dedup --head $HEADS/passages.npz $ORDER
  for r in w300_passages_sag2 w300_passages_head musique_passages_head; do
    save $r musique pool_passages
  done
}

answers() {
  local x whole="--unit-pool $DATA/musique/pool_passages.npz"
  cut 1k_5passages musique_passages_head p5 $whole
  cut 1k_5events musique_head k5
  cut w300_5passages w300_passages_head p5 $whole
  cut w300_5events w300_head k5
  cut w300_600tokens w300_head b600
  cut w300_same_tokens w300_head bsel --budget-from $RUNS/selections/w300_5passages.json
  cut w300_sag2_5events w300_sag2 k5
  cut w300_sag2_5passages w300_passages_sag2 p5 $whole
  for x in 1k_5passages 1k_5events w300_5passages w300_5events w300_600tokens w300_same_tokens w300_sag2_5events \
    w300_sag2_5passages; do
    answer $x --selection $RUNS/selections/$x.json
  done
  if [ ! -s $RUNS/selections/rag4.json ]; then
    $WB rag --pool-dir $DATA/musique --model $LM --embedder $EMB --reranker $RER --out $RUNS/selections/rag.json \
      --out-short $RUNS/selections/rag4.json
  fi
  answer 1k_rag --excerpts $RUNS/selections/rag.json
  answer 1k_rag4 --excerpts $RUNS/selections/rag4.json
  echo "string match is in the log above; for judged accuracy: which-bridges grade-export / grade-import (README)"
}

thinking() {
  local x
  for x in w300_5passages w300_same_tokens; do
    answer ${x}_thinking --selection $RUNS/selections/$x.json --think 2048 --steer assets/steering.npz
  done
}

checks() {
  local position s found=""
  local candidates="--dump $RUNS/cands_full --pool $DATA/musique_train/pool.npz"
  for position in corpus passage; do
    $WB check-groups $candidates --position $position --out $RUNS/tables/groups_$position.md
    $WB check-models $candidates --position $position --out $RUNS/tables/models_$position.md
  done
  $WB check-layout $candidates --out $RUNS/tables/layout.md
  for s in musique 2wiki hotpotqa; do
    found="$found --found $DATA/$s:$RUNS/${s}_full.jsonl:$RUNS/${s}_sag2.jsonl"
  done
  $WB check-pool-order $DATA/musique $DATA/2wiki $DATA/hotpotqa $DATA/musique_train $found --out $RUNS/tables/pool_order.md
}

judge() {
  $WB judge-train --reads data/judge_reads_musique.jsonl.gz $DATA/musique_train/pool.npz --model $LM --out $RUNS/judge
}

# --- run ---------------------------------------------------------------------------------------------------------------

if [ $# -eq 0 ]; then
  sed -n '2,/^set -eu/{/^set -eu/d;s/^# \{0,1\}//;p;}' "$0"
  exit 1
fi
for step in "$@"; do
  case $step in
    pools|heads|main|fixes|embedder|fusion|order|hosted|locomo|passages|answers|thinking|checks|judge) $step ;;
    *) echo "unknown step: $step" >&2; exit 1 ;;
  esac
done
