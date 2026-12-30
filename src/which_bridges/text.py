"""Words, answers and the sentence rule that cuts a passage into events."""

from __future__ import annotations

import re
import string
import time

_WORD = re.compile(r"[^\W_]+")


def stamp(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def time_left(done: int, total: int, t0: float) -> str:
    """Progress since t0 (time.perf_counter()), for a run's log."""
    minutes = (time.perf_counter() - t0) / 60
    return f"{done}/{total} | {minutes:.1f} min elapsed, ~{minutes / done * (total - done):.0f} min left"


def normalize_words(text: str) -> list[str]:
    """Lowercased runs of a-z / 0-9 (the gold rules and the RAG baseline's BM25)."""
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def normalize_answer(text: str) -> str:
    """SQuAD-style: lowercase, no punctuation, no articles ("and" is dropped too), single spaces."""
    text = "".join(ch for ch in str(text).lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the|and)\b", " ", text).split())


def event_words(texts: list[str]) -> list[tuple[int, str]]:
    """Words over a token sequence (each token's decoded text): runs of letters / digits in the joined text, lowercased,
    each with the index of the token its first character is in. A token may hold several words or part of one."""
    out, full, starts, at = [], "".join(texts), [], 0
    if not full:
        return []
    for t in texts:
        starts.append(at)
        at += len(t)
    i = 0
    for m in _WORD.finditer(full):
        while i + 1 < len(starts) and starts[i + 1] <= m.start():
            i += 1
        out.append((i, m.group(0).lower()))
    return out


# --- events: at most two sentences of a passage -----------------------------------------------------------------------


def sentence_ends(tokenizer) -> set[int]:
    """Token ids that end a sentence: a newline anywhere in the token, or . ! ? at its end (closing quotes and brackets
    skipped). Special tokens never do."""
    special = set(tokenizer.all_special_ids) | set(getattr(tokenizer, "added_tokens_decoder", {}))
    out = set()
    for t, i in tokenizer.get_vocab().items():
        if i in special:
            continue
        x = t.replace("Ġ", " ").replace("Ċ", "\n")
        if "\n" in x or x.rstrip("\"')]”’ ").endswith((".", "!", "?")):
            out.add(i)
    return out


def cut_events(
    ids: list[int], ends: set[int], sentences: int = 2, min_tokens: int = 8, max_tokens: int = 64
) -> list[list[int]]:
    """A passage's token ids cut into events: after `sentences` sentence ends (an end counts once the event has
    min_tokens, and not right after another end) or at max_tokens."""
    out, start, seen, n = [], 0, 0, len(ids)
    for i, t in enumerate(ids):
        length = i + 1 - start
        empty = i > start and ids[i - 1] in ends
        seen += t in ends and length >= min_tokens and not empty
        if length >= max_tokens or seen >= sentences or (i == n - 1 and length >= min_tokens):
            out.append(ids[start : i + 1])
            start, seen = i + 1, 0
    if start < n:
        out.append(ids[start:])
    return out
