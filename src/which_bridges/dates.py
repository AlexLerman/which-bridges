"""Relative dates resolved where they are said, for the RAG baseline on LoCoMo: "last weekend I went hiking", said on
20 July 2023, becomes "last weekend, 15-16 July 2023, I went hiking". English rules for the expressions common there;
vague ones ("recently") get the date they were said. The loop's own events keep the original wording."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
NUMBERS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_DAY = "monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tues?|wed|thur?s?|fri|sat|sun"
_NUM = r"\d+|" + "|".join(NUMBERS)
_UNIT = "days?|weeks?|months?|years?"


def fmt(d: date) -> str:
    return f"{d.day} {d:%B %Y}"


def _span(a: date, b: date) -> str:
    if a.month == b.month:
        return f"{a.day}-{b.day} {b:%B %Y}"
    return f"{fmt(a)} - {fmt(b)}" if a.year != b.year else f"{a.day} {a:%B} - {b.day} {b:%B %Y}"


def _month(d: date, delta: int) -> str:
    m = d.month - 1 + delta
    return f"{date(d.year + m // 12, m % 12 + 1, 1):%B %Y}"


def _monday(d: date, weeks: int = 0) -> date:
    return d - timedelta(days=d.weekday()) + timedelta(weeks=weeks)


def _week(d: date, weeks: int) -> str:
    return f"the week of {fmt(_monday(d, weeks))}"


def _weekend(d: date, weeks: int) -> str:
    """The weekend at the end of the week `weeks` from d's."""
    return _span(_monday(d, weeks) + timedelta(days=5), _monday(d, weeks) + timedelta(days=6))


def _this_weekend(d: date) -> str:
    return _weekend(d, -1 if d.weekday() == 0 else 0)  # said on a Monday, it is the one just gone


def _weekday(d: date, name: str, sign: int) -> str:
    """The nearest such weekday before (-1) or after (+1) d."""
    return fmt(d + timedelta(days=sign * ((sign * (DAYS.index(name.lower()[:3]) - d.weekday())) % 7 or 7)))


def _shift(d: date, number: str, unit: str, sign: int) -> str:
    n = sign * (int(number) if number.isdigit() else NUMBERS[number.lower()])
    unit = unit.lower().rstrip("s")
    if unit == "day":
        return fmt(d + timedelta(days=n))
    if unit == "week":
        return _week(d, n)
    return _month(d, n) if unit == "month" else str(d.year + n)


# (pattern, (said on, match) -> the date). Earlier rules win where matches overlap.
RULES = [
    (re.compile(rf"\b{p}\b", re.IGNORECASE), f)
    for p, f in (
        (r"yesterday", lambda d, m: fmt(d - timedelta(days=1))),
        (r"last night", lambda d, m: fmt(d - timedelta(days=1))),
        (r"(?:today|tonight|this morning|this afternoon|this evening)", lambda d, m: fmt(d)),
        (r"tomorrow", lambda d, m: fmt(d + timedelta(days=1))),
        (r"(?:last|past) weekend", lambda d, m: _weekend(d, -1)),
        (r"over the weekend", lambda d, m: _weekend(d, -1) if d.weekday() < 5 else _this_weekend(d)),
        (r"this weekend", lambda d, m: _this_weekend(d)),
        (r"next weekend", lambda d, m: _weekend(d, 1)),
        (r"(?:last|past) week", lambda d, m: _week(d, -1)),
        (r"(?:this|earlier this) week", lambda d, m: _week(d, 0)),
        (r"next week", lambda d, m: _week(d, 1)),
        (r"(?:last|past) month", lambda d, m: _month(d, -1)),
        (r"(?:this|earlier this) month", lambda d, m: _month(d, 0)),
        (r"next month", lambda d, m: _month(d, 1)),
        (r"(?:last|past) year", lambda d, m: str(d.year - 1)),
        (r"(?:this|earlier this) year", lambda d, m: str(d.year)),
        (r"next year", lambda d, m: str(d.year + 1)),
        (r"last summer", lambda d, m: f"summer {d.year if d.month > 8 else d.year - 1}"),
        (rf"last ({_DAY})", lambda d, m: _weekday(d, m.group(1), -1)),
        (rf"next ({_DAY})", lambda d, m: _weekday(d, m.group(1), 1)),
        (rf"({_NUM}) ({_UNIT}) ago", lambda d, m: _shift(d, m.group(1), m.group(2), -1)),
        (rf"in ({_NUM}) ({_UNIT})", lambda d, m: _shift(d, m.group(1), m.group(2), 1)),
        (rf"({_NUM}) ({_UNIT}) from now", lambda d, m: _shift(d, m.group(1), m.group(2), 1)),
        (
            r"(?:a few|a couple of|couple of|few|several) (?:days|weeks|months|years) ago",
            lambda d, m: f"as of {fmt(d)}",
        ),
        (r"(?:recently|lately|the other day)", lambda d, m: f"as of {fmt(d)}"),
    )
]
_FIGURATIVE = re.compile(r"\blike (?:it was |it's |just |only )?$", re.IGNORECASE)  # "feels like just yesterday"


def session_date(text: str) -> date:
    """LoCoMo's session times look like '1:56 pm on 8 May, 2023'."""
    return datetime.strptime(text.split(" on ", 1)[-1].strip(), "%d %B, %Y").date()


def resolve(text: str, said_on: date) -> str:
    spans: list[tuple[int, int, str]] = []
    for pattern, rule in RULES:
        for m in pattern.finditer(text):
            if not any(m.start() < e and s < m.end() for s, e, _ in spans) and not _FIGURATIVE.search(
                text[: m.start()]
            ):
                spans.append((m.start(), m.end(), rule(said_on, m)))
    for _, end, note in sorted(spans, reverse=True):
        rest = text[end:]
        pause = not rest.strip() or rest.lstrip()[0] in ".,;:!?)\"'”-–—"  # the sentence already pauses here
        text = f"{text[:end]}, {note}{'' if pause else ','}{rest}"
    return text
