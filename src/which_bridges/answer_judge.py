"""Grading answers with an external language model, blind.

`export` pools the answers of several runs on the same questions into one request: which run gave an answer is hidden,
each distinct (question, answer) is graded once, and the shuffled list holds hidden controls (the gold as the answer:
should be CORRECT; another question's gold: should be WRONG) and hidden repeats (once in the first third, once in the
last). `import` reads the reply and stops, writing nothing, when verdicts are missing or the controls or repeats fail.
J = the share CORRECT. The paper's judge: Gemini Helium (high), in requests of about 300 items.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .data import read_rows
from .measures import paired_ci

CODES = {"C": "CORRECT", "P": "PARTIAL", "W": "WRONG"}
SIZE = 10  # answers a block line
MAX_MISSING, MIN_CONTROLS, MIN_REPEATS = 0.01, 0.9, 0.9
LINE = re.compile(r"^\s*\**\s*B(\d+)\s*\**\s*[:\-]\s*(.+?)\s*$")
INSTRUCTIONS = """# Grading request: answers to questions about documents an assistant has read

You are grading answers that an AI assistant gave to multi-hop questions about short documents (Wikipedia paragraphs) it had read earlier (HotpotQA, 2WikiMultihopQA and MuSiQue questions). For each item you get the question, the gold (reference) answer, sometimes with other accepted forms, and the assistant's answer. Grade whether the assistant's answer is right, judging meaning rather than wording. Answers may be long; grade the answer they commit to, ignoring extra explanation unless it contradicts that answer.

**Labels**
- **CORRECT**: conveys the same information as the gold answer (or one of its accepted forms). Different wording, extra detail or a fuller name is fine; for yes/no questions the answer must give the same yes or no; for dates, the same date (a less precise date that is still unambiguous, e.g. the right year when the gold is a year, is fine).
- **PARTIAL**: gets the gist but misses or gets wrong a key specific the question asks for (e.g. the right person but the wrong date), or gives the right answer alongside a conflicting one without choosing.
- **WRONG**: different information, an answer that is merely on the same topic (often an intermediate entity from the question's chain instead of the final answer), or a refusal ("not mentioned", "I don't know").

Be strict about answers that are on the right topic but state different specifics: those are WRONG, not CORRECT.

"""  # noqa: E501


def output_format(n: int) -> str:
    blocks = (n + SIZE - 1) // SIZE
    example = " ".join(list(CODES)[i % len(CODES)] for i in range(SIZE))
    return (
        f"**Output format**: blocks of {SIZE} items, one line per block, in order, and nothing else. Items "
        f"are numbered from 1 in the order listed; block B001 holds items 1-{SIZE}, B002 items {SIZE + 1}-{2 * SIZE}, "
        "and so on. Each line is the block number, a colon, then one code per item separated by spaces "
        f"({', '.join(f'{c} = {m}' for c, m in CODES.items())}), e.g.\n"
        f"B001: {example}\n\nThere are {n} items in {blocks} blocks (the last has {n - (blocks - 1) * SIZE}). "
        "Every block line must have exactly as many codes as its block has items. If you cannot finish in one reply, "
        'stop at the end of a block; when told "continue", resume with the next block.\n\n## Items\n\n'
    )


def parse(text: str, ids: list[str]) -> tuple[dict[str, str], list[str]]:
    """(label by item id, problems). A line with a wrong number of codes or an unknown code rejects its block only."""
    labels, problems, seen, blocks = {}, [], set(), (len(ids) + SIZE - 1) // SIZE
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        b, got = int(m.group(1)), m.group(2).replace(",", " ").split()
        want = ids[(b - 1) * SIZE : b * SIZE] if b >= 1 else []
        if not 1 <= b <= blocks:
            problems.append(f"B{b:03d}: no such block")
        elif b in seen:
            problems.append(f"B{b:03d}: repeated (the first is kept)")
        else:
            seen.add(b)
            if len(got) != len(want) or any(c not in CODES for c in got):
                problems.append(f"B{b:03d}: {len(got)} codes for {len(want)} items, or an unknown code")
            else:
                labels.update({i: CODES[c] for i, c in zip(want, got)})
    problems += [f"B{b:03d}: missing" for b in range(1, blocks + 1) if b not in seen]
    return labels, problems


def make_entries(
    questions: list[dict], runs: dict[str, dict[str, str]], controls: int, repeats: int, seed: int
) -> list[dict]:
    """The request's items in order. runs: name -> {question id: answer}."""
    rng, by, qs = random.Random(seed), {}, [q for q in questions if any(q["id"] in r for r in runs.values())]
    for name, answers in runs.items():
        for q in qs:
            if q["id"] in answers:
                by.setdefault((q["id"], answers[q["id"]].strip()), []).append(name)
    row = {q["id"]: q for q in qs}

    def gold(q):
        return q["answer"] + (
            f" (also accepted: {'; '.join(x)})" if (x := [v for v in q["aliases"] if v and v != q["answer"]]) else ""
        )

    def item(q, answer, **more):
        return {
            "qid": q["id"],
            "question": q["question"],
            "gold": gold(q),
            "answer": answer,
            **more,
        }

    entries = [item(row[i], answer, runs=names) for (i, answer), names in by.items()]
    real = list(entries)
    entries += [item(q, q["answer"], control="CORRECT") for q in rng.sample(qs, min(controls, len(qs)))]
    for q in rng.sample(qs, min(controls, len(qs))):
        others = [x["answer"] for x in qs if x["answer"] != q["answer"]]
        if others:
            entries.append(item(q, rng.choice(others), control="WRONG"))
    rng.shuffle(entries)
    picked = rng.sample(real, min(repeats, len(real)))
    rest = [e for e in entries if not any(e is p for p in picked)]
    third = len(rest) // 3
    for k, e in enumerate(picked):
        rest.insert(rng.randrange(third + 1), {**e, "first": k})
    for k, e in enumerate(picked):
        rest.insert(
            rng.randrange(len(rest) - third, len(rest) + 1),
            {kk: v for kk, v in e.items() if kk != "runs"} | {"second": k},
        )
    return [{"id": f"m{n:04d}", **e} for n, e in enumerate(rest, 1)]


def check(entries: list[dict], labels: dict[str, str]) -> list[str]:
    """What stops an import."""
    out, missing = [], [e["id"] for e in entries if e["id"] not in labels]
    if len(missing) > MAX_MISSING * len(entries):
        out.append(f"{len(missing)} of {len(entries)} items have no verdict")
    ctrl = [labels.get(e["id"]) == e["control"] for e in entries if "control" in e]
    first = {e["first"]: labels.get(e["id"]) for e in entries if "first" in e}
    rep = [
        labels.get(e["id"]) is not None and labels.get(e["id"]) == first[e["second"]] for e in entries if "second" in e
    ]
    print(f"controls {sum(ctrl)}/{len(ctrl)}, repeats {sum(rep)}/{len(rep)}")
    if ctrl and np.mean(ctrl) < MIN_CONTROLS:
        out.append(f"controls right {sum(ctrl)}/{len(ctrl)}")
    if rep and np.mean(rep) < MIN_REPEATS:
        out.append(f"repeats the same {sum(rep)}/{len(rep)}")
    return out


def table(verdicts: dict[str, dict[str, str]], hops: dict[str, int], base: str | None = None) -> str:
    """verdicts: run -> {question id: label}. J (%) overall and by hop count; differences to `base`, paired."""
    hs = sorted({hops[q] for v in verdicts.values() for q in v})
    lines = [
        "| run | n | J | " + " | ".join(f"{h}-hop" for h in hs) + (f" | - {base}" if base else "") + " |",
        "| --- | --- | --- |" + " --- |" * (len(hs) + bool(base)),
    ]

    def j(v, qs):
        return f"{100 * np.mean([v[q] == 'CORRECT' for q in qs]):.1f}" if qs else ""

    for name, v in verdicts.items():
        cells = [name, str(len(v)), j(v, list(v))] + [j(v, [q for q in v if hops[q] == h]) for h in hs]
        if base:
            d = [100.0 * ((v[q] == "CORRECT") - (verdicts[base][q] == "CORRECT")) for q in v if q in verdicts[base]]
            lo, hi = paired_ci(d, n_boot=10_000)
            cells.append("" if name == base else f"{np.mean(d):+.1f} [{lo:+.1f}, {hi:+.1f}]")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def add_export_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("runs", nargs="+", help="NAME=answers.jsonl, from `read`")
    ap.add_argument("--questions", type=Path, required=True, help="pools/SET/gold.jsonl")
    ap.add_argument(
        "--out", type=Path, required=True, help="a folder: request.md (to the judge) and key.json (kept back)"
    )
    ap.add_argument("--controls", type=int, default=10, help="hidden controls of each kind")
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument(
        "--part", default="1/1", help="K/N: only every N-th question; all runs' answers to a question stay together"
    )
    ap.add_argument("--seed", type=int, default=0)


def main_export(a: argparse.Namespace) -> None:
    k, n = map(int, a.part.split("/"))
    answers = {
        name: {r["id"]: r["prediction"] for r in read_rows(Path(f))} for name, f in (x.split("=", 1) for x in a.runs)
    }
    qs = [q for q in read_rows(a.questions) if any(q["id"] in v for v in answers.values())]
    entries = make_entries([q for i, q in enumerate(qs) if i % n == k - 1], answers, a.controls, a.repeats, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    blind = "".join(
        json.dumps({x: e[x] for x in ("id", "question", "gold", "answer")}, ensure_ascii=False) + "\n" for e in entries
    )
    (a.out / "request.md").write_text(INSTRUCTIONS + output_format(len(entries)) + blind, encoding="utf-8")
    (a.out / "key.json").write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(entries)} items -> {a.out / 'request.md'}")


def add_import_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "replies", nargs="+", help="DIR=reply.txt: an export's folder and the judge's reply to it (one per part)"
    )
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--base", help="the run the others are compared with")
    ap.add_argument("--out", type=Path, required=True, help="verdicts (.json): {run: {question id: label}}")


def main_import(a: argparse.Namespace) -> None:
    verdicts: dict[str, dict[str, str]] = {}
    for spec in a.replies:
        d, reply = spec.split("=", 1)
        entries = json.loads((Path(d) / "key.json").read_text(encoding="utf-8"))
        labels, problems = parse(Path(reply).read_text(encoding="utf-8"), [e["id"] for e in entries])
        print(f"{d}: {dict(Counter(labels.values()))}", *problems, sep="\n  ")
        stop = check(entries, labels)
        if stop:
            raise SystemExit(f"{d}: not imported, nothing written: " + "; ".join(stop))
        for e in entries:
            for name in e.get("runs", []) if e["id"] in labels else ():
                verdicts.setdefault(name, {})[e["qid"]] = labels[e["id"]]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(verdicts))
    print(table(verdicts, {q["id"]: q["hops"] for q in read_rows(a.questions)}, a.base))


def add_table_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("verdicts", type=Path, help="results/answers/X.json")
    ap.add_argument("--base")


def main_table(a: argparse.Namespace) -> None:
    """A saved round: one character a question for every run (C, P, W; S or - for the string match)."""
    d = json.loads(a.verdicts.read_text())
    hops = dict(zip(d["ids"], map(int, d["hops"])))
    print(table({run: {q: CODES[c] for q, c in zip(d["ids"], v)} for run, v in d["verdicts"].items()}, hops, a.base))
    print(
        "\nString match (%): "
        + ", ".join(f"{run} {100 * np.mean([c == 'S' for c in v]):.1f}" for run, v in d["string_match"].items())
    )
