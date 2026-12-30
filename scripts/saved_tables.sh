#!/bin/bash
# Prints the paper's tables from the saved per-question results in results/ (no model, no GPU, under a minute).
#
#   bash scripts/saved_tables.sh [NAME ...]   (default: all)
#
# Names: main gain budget hosted locomo fixes fusion embedder groups order passages answers thinking head
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" TRANSFORMERS_VERBOSITY=error

WB="${PYTHON:-python} -m which_bridges.cli"
R=results/recall
A=results/answers
C=results/checks
MAIN_RUNS="musique_sag2 musique_full 2wiki_sag2 2wiki_full hotpotqa_sag2 hotpotqa_full"

# --- building blocks ---------------------------------------------------------------------------------------------------

specs() {  # RUN...: NAME=file for each run
  local r
  for r in "$@"; do echo "$r=$R/$r.json.gz"; done
}

recall() { $WB recall $(specs "$@"); }

pair() {  # NEW BASE: the paired differences the paper reports
  echo
  echo "### $1 against $2"
  $WB compare --new $R/$1.json.gz --base $R/$2.json.gz \
    | grep -E "^\| (arm|---|J1 \| every@600|J2 \| (R@5|all@10|all@16|every@600))"
}

share() {  # FUSION HEAD BASE: the fusion's share of the head's gain
  echo
  echo "### $1 against $2"
  $WB share --base $R/$3.json.gz --head $R/$2.json.gz --fusion $R/$1.json.gz
}

check_order() {  # HEAD BASE SHUFFLED_HEAD SHUFFLED_BASE
  $WB check-order --head $R/$1.json.gz --base $R/$2.json.gz --shuffled-head $R/$3.json.gz --shuffled-base $R/$4.json.gz
}

# --- tables ------------------------------------------------------------------------------------------------------------

main() {
  echo "## Main results"
  recall $MAIN_RUNS
}

gain() {
  local s
  echo "## The gain, paired"
  for s in musique 2wiki hotpotqa; do pair ${s}_full ${s}_sag2; done
}

budget() {
  echo "## Complete evidence by token budget"
  $WB budget $(specs $MAIN_RUNS)
}

hosted() {
  local j
  echo "## Two hosted judges"
  recall musique_sag2 musique_head hosted_gemini_sag2 hosted_gemini_head hosted_d13_sag2 hosted_d13_head
  for j in gemini d13; do
    pair hosted_${j}_head hosted_${j}_sag2
    pair hosted_${j}_sag2 musique_sag2
    pair hosted_${j}_head musique_head
  done
  pair hosted_gemini_head hosted_d13_head
}

locomo() {
  echo "## Long conversations (LoCoMo)"
  $WB locomo --saved $R/locomo.json.gz
}

fixes() {
  local s
  echo "## The head and the fixes"
  for s in musique 2wiki; do
    recall ${s}_sag2 ${s}_fixes ${s}_head ${s}_full
    pair ${s}_head ${s}_sag2
    pair ${s}_fixes ${s}_sag2
    pair ${s}_full ${s}_head
  done
}

fusion() {
  local s n
  echo "## Selection without training"
  recall musique_sag2 musique_fusion4 musique_fusion6 musique_head 2wiki_sag2 2wiki_fusion4 2wiki_fusion6 2wiki_head \
    w300_sag2 w300_fusion4 w300_fusion6 w300_head w300_fusion_words w300_fusion_no_embedder w300_head_no_embedder \
    w300_shuffled_sag2 w300_shuffled_fusion4 w300_shuffled_head
  for s in musique 2wiki; do
    for n in 4 6; do share ${s}_fusion$n ${s}_head ${s}_sag2; done
  done
  share w300_fusion_words w300_head_no_embedder w300_sag2
  share w300_fusion_no_embedder w300_head_no_embedder w300_sag2
  share w300_shuffled_fusion4 w300_shuffled_head w300_shuffled_sag2
}

embedder() {
  echo "## With and without an embedder"
  recall w300_sag2 w300_head_no_embedder w300_head w300_hybrid_sag2 w300_hybrid_head
  pair w300_head_no_embedder w300_sag2
  pair w300_head w300_head_no_embedder
  pair w300_hybrid_head w300_head
}

groups() {
  cat $C/groups_corpus.md $C/groups_passage.md $C/models_corpus.md $C/models_passage.md $C/layout.md $C/pool_order.md
}

order() {
  local s
  echo "## The passages in a random order"
  check_order w300_head w300_sag2 w300_shuffled_head w300_shuffled_sag2
  for s in 2wiki hotpotqa; do
    echo
    echo "### $s"
    check_order ${s}_full ${s}_sag2 ${s}300_shuffled_full ${s}300_shuffled_sag2
  done
  pair w300_shuffled_sag2 w300_sag2
  pair w300_shuffled_head w300_head
  pair w300_shuffled_head w300_shuffled_head_order_free
}

passages() {
  echo "## Events or passages"
  recall w300_sag2 w300_passages_sag2 w300_head w300_passages_head musique_head musique_passages_head
  pair w300_passages_head w300_head
  pair musique_passages_head musique_head
}

answers() {
  echo "## Answers"
  $WB grade-table $A/musique.json --base "5 passages"
  $WB grade-table $A/w300_units.json --base "5 passages"
  $WB grade-table $A/w300_sag2.json --base "Our SAG2 loop, 5 events"
}

thinking() {
  echo "## A reader that thinks"
  $WB grade-table $A/w300_thinking.json --base "5 passages, no thinking"
}

head() { cat $C/head_fit.md; }

# --- run ---------------------------------------------------------------------------------------------------------------

ALL="main gain budget hosted locomo fixes fusion embedder groups order passages answers thinking head"
for name in ${*:-$ALL}; do
  case " $ALL " in
    *" $name "*) $name; echo ;;
    *) echo "unknown table: $name (one of: $ALL)" >&2; exit 1 ;;
  esac
done
