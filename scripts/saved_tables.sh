#!/bin/bash
# Prints the paper's tables from the saved per-question results in results/ (no model, no GPU, under a minute).
#   bash scripts/saved_tables.sh [main|gain|budget|locomo|fixes|embedder|groups|order|passages|answers|thinking|head]   (default: all)
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" TRANSFORMERS_VERBOSITY=error
WB="${PYTHON:-python} -m which_bridges.cli"
R=results/recall
run() { echo "$1=$R/$1.json.gz"; }
pair() { echo; echo "### $1 against $2"; $WB compare --new $R/$1.json.gz --base $R/$2.json.gz | grep -E "^\| (arm|---|J1 \| every@600|J2 \| (R@5|all@10|all@16|every@600))"; }
main() { echo "## Main results"; $WB recall $(run musique_sag2) $(run musique_full) $(run 2wiki_sag2) $(run 2wiki_full) $(run hotpotqa_sag2) $(run hotpotqa_full); }
gain() { echo "## The gain, paired"; for s in musique 2wiki hotpotqa; do pair ${s}_full ${s}_sag2; done; }
budget() { echo "## Complete evidence by token budget"; $WB budget $(run musique_sag2) $(run musique_full) $(run 2wiki_sag2) $(run 2wiki_full) $(run hotpotqa_sag2) $(run hotpotqa_full); }
locomo() { echo "## Long conversations (LoCoMo)"; $WB locomo --saved $R/locomo.json.gz; }
order() { echo "## The passages in a random order"; $WB check-order --head $R/w300_head.json.gz --base $R/w300_sag2.json.gz --shuffled-head $R/w300_shuffled_head.json.gz --shuffled-base $R/w300_shuffled_sag2.json.gz
  pair w300_shuffled_sag2 w300_sag2; pair w300_shuffled_head w300_head; pair w300_shuffled_head w300_shuffled_head_order_free; }
fixes() { echo "## The head and the fixes"; for s in musique 2wiki; do $WB recall $(run ${s}_sag2) $(run ${s}_fixes) $(run ${s}_head) $(run ${s}_full); pair ${s}_head ${s}_sag2; pair ${s}_fixes ${s}_sag2; pair ${s}_full ${s}_head; done; }
embedder() { echo "## With and without an embedder"; $WB recall $(run w300_sag2) $(run w300_head_no_embedder) $(run w300_head) $(run w300_hybrid_sag2) $(run w300_hybrid_head)
  pair w300_head_no_embedder w300_sag2; pair w300_head w300_head_no_embedder; pair w300_hybrid_head w300_head; }
passages() { echo "## Events or passages"; $WB recall $(run w300_sag2) $(run w300_passages_sag2) $(run w300_head) $(run w300_passages_head) $(run musique_head) $(run musique_passages_head); pair w300_passages_head w300_head; pair musique_passages_head musique_head; }
answers() { echo "## Answers"; A=results/answers; $WB grade-table $A/musique.json --base "5 passages"; $WB grade-table $A/w300_units.json --base "5 passages"; $WB grade-table $A/w300_sag2.json --base "SAG2's loop, 5 events"; }
thinking() { echo "## A reader that thinks"; $WB grade-table results/answers/w300_thinking.json --base "5 passages, no thinking"; }
head() { cat results/checks/head_fit.md; }
groups() { cat results/checks/groups_corpus.md results/checks/groups_passage.md results/checks/layout.md results/checks/pool_order.md; }
for t in ${*:-main gain budget locomo fixes embedder groups order passages answers thinking head}; do $t; echo; done
