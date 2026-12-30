"""which-bridges COMMAND: every step of the paper, from the public files to the tables."""

from __future__ import annotations

import argparse
import importlib

# command: (module, its arguments, its main, what it does)
COMMANDS = {
    "pools": ("data", "add_arguments", "main", "build the pools and gold from the public benchmark files"),
    "run": ("loop", "add_arguments", "main", "the judged loop over a pool's questions (GPU)"),
    "recall": ("measures", "add_recall_arguments", "main_recall", "recall of one or more loops"),
    "compare": (
        "measures",
        "add_compare_arguments",
        "main_compare",
        "two loops on the same questions, paired intervals",
    ),
    "fit": ("head", "add_arguments", "main", "fit the head on a loop's dumped candidates (CPU)"),
    "select": ("cuts", "add_arguments", "main", "cut a loop's rankings to what the reader gets"),
    "rag": ("rag", "add_arguments", "main", "the answer baseline: hybrid RAG + reranker (GPU)"),
    "locomo-rag": ("locomo", "add_rag_arguments", "main_rag", "LoCoMo: the RAG baseline's ranking (GPU)"),
    "locomo": (
        "locomo",
        "add_arguments",
        "main",
        "LoCoMo: evidence turns found, paired intervals over questions and conversations",
    ),
    "judge-train": (
        "judge_train",
        "add_arguments",
        "main",
        "train the judge's adapter on a teacher's probabilities (GPU)",
    ),
    "budget": (
        "measures",
        "add_budget_arguments",
        "main_budget",
        "complete evidence against the token budget (the paper's figure)",
    ),
    "check-order": (
        "measures",
        "add_order_arguments",
        "main_order",
        "the head's gain with the passages shuffled, against file order",
    ),
    "share": ("measures", "add_share_arguments", "main_share", "an untrained fusion's share of the head's gain"),
    "check-models": (
        "checks",
        "add_models_arguments",
        "main_models",
        "untrained fusions, boosted trees and a small network in the head's place (CPU)",
    ),
    "check-groups": (
        "checks",
        "add_groups_arguments",
        "main_groups",
        "the head without each feature group, or with fewer questions (CPU)",
    ),
    "check-layout": ("checks", "add_head_arguments", "main_layout", "the head and the pool's file order (CPU)"),
    "check-pool-order": (
        "checks",
        "add_pool_order_arguments",
        "main_pool_order",
        "how close a question's gold passages sit (CPU)",
    ),
    "grade-export": (
        "answer_judge",
        "add_export_arguments",
        "main_export",
        "a blind grading request for an external judge",
    ),
    "grade-import": ("answer_judge", "add_import_arguments", "main_import", "the external judge's reply -> verdicts"),
    "grade-table": ("answer_judge", "add_table_arguments", "main_table", "accuracy from saved verdicts"),
    "read": ("reader", "add_arguments", "main", "answer from a selection or from RAG excerpts (GPU)"),
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="which-bridges", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")
    import sys

    args = sys.argv[1:] if argv is None else argv
    for name, (module, add, _, text) in COMMANDS.items():
        p = sub.add_parser(name, help=text, description=text)
        if name in args[:1]:  # only the chosen command's module is imported
            getattr(importlib.import_module(f"which_bridges.{module}"), add)(p)
    a = ap.parse_args(args)
    module, _, run, _ = COMMANDS[a.command]
    getattr(importlib.import_module(f"which_bridges.{module}"), run)(a)


if __name__ == "__main__":
    main()
