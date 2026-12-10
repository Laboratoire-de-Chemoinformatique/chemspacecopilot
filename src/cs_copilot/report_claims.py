"""Checks for explicit population counts in scientific reports and figure captions."""

from __future__ import annotations

import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from itertools import chain

# Thousands separators and plain digits are accepted. Never match the tail of a
# decimal or a signed number as a different count.
_NUMBER = r"\d+(?:[,\u00a0\u202f ]\d{3}(?!\d))*"
_COUNT = re.compile(
    rf"(?<![\w.,+-])(?:(?P<numerator>{_NUMBER})\s*(?:/|\bout\s+of\b|\bof\b)\s*)?"
    rf"(?P<count>{_NUMBER})\s+(?:distinct\s+|unique\s+|original\s+)?"
    r"(?P<unit>compounds?|molecules?|observations?|assays?|rows?)\b",
    re.I,
)


_LABELED_COUNT = re.compile(
    rf"\b(?:total\s+|number of\s+)?(?P<unit>compounds?|molecules?|observations?|assays?|rows?)"
    rf"(?:\s+(?:count|denominator))?\s*:\s*(?P<count>{_NUMBER})(?!\w|\.\d)",
    re.I,
)


def population_counts(frame, *, compound_rows: bool = False) -> dict[str, int]:
    """Quantity labels reflect original identities when the source supplies them."""
    counts = {"row": len(frame)}
    for unit, columns in {
        "compound": ("compound_id", "molecule_chembl_id"),
        "observation": ("observation_id", "activity_id"),
    }.items():
        column = next((name for name in columns if name in frame), None)
        if column is not None:
            ids = frame[column]
            if ids.notna().all() and ids.astype(str).str.strip().ne("").all():
                counts[unit] = int(ids.nunique())
        elif unit == "compound" and compound_rows:
            counts[unit] = len(frame)
    return counts


def inspect_counts(text: str, counts: Mapping[str, int]) -> tuple[bool, list[str]]:
    """Check each explicit count against its named population, including denominators."""
    grounded = False
    errors = []
    for match in chain(_COUNT.finditer(text), _LABELED_COUNT.finditer(text)):
        if match["unit"].lower().startswith("row") and re.match(
            r"\s+(?:without identifiers|in named population)\b", text[match.end() :], re.I
        ):
            # The coverage table explains missing IDs separately from its row total.
            continue
        unit = match["unit"].lower().rstrip("s")
        unit = "compound" if unit == "molecule" else unit
        expected = counts.get(unit)
        count = int(re.sub(r"\D", "", match["count"]))
        numerator = match.groupdict().get("numerator")
        if expected is None:
            errors.append(f"{match[0]}: {unit} denominator unavailable")
        elif count != expected:
            errors.append(f"{match[0]}: expected {expected} {unit}(s)")
        elif numerator is not None and int(re.sub(r"\D", "", numerator)) > count:
            errors.append(f"{match[0]}: numerator exceeds denominator")
        else:
            grounded = True
    return grounded, errors


_MEASUREMENT = re.compile(
    r"(?<![\w.-])(?P<id>[\w.-]+)\s*(?:\((?P<compound>[^()\n]+)\))?\s*[:|]?\s*"
    r"(?P<relation><=|>=|[=<>~≤≥])\s*(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*(?P<unit>[a-zA-Zµμ][a-zA-Zµμ0-9/%.-]*)(?<!\.)"
)


def measurement_errors(text: str, frame) -> list[str]:
    """Validate explicit ID, qualifier, value and unit against the original observation."""
    fields = next(
        (
            cols
            for cols in (
                ("observation_id", "relation", "value", "unit"),
                ("activity_id", "standard_relation", "standard_value", "standard_units"),
            )
            if set(cols) <= set(frame)
        ),
        None,
    )
    if fields is None:
        return []
    id_col, relation_col, value_col, unit_col = fields
    observed = frame.set_index(frame[id_col].astype(str))
    errors = []
    equivalents = str.maketrans({"≤": "<=", "≥": ">=", "μ": "µ"})
    for match in _MEASUREMENT.finditer(text):
        if match["id"] not in observed.index:
            continue
        row = observed.loc[match["id"]]
        if row.ndim != 1:
            errors.append(f"{match['id']}: ambiguous observation ID")
            continue
        unit = str(row[unit_col]).strip().translate(equivalents)
        relation = str(row[relation_col]).strip().translate(equivalents)
        try:
            same_value = Decimal(str(row[value_col])) == Decimal(match["value"])
        except InvalidOperation:
            same_value = False
        if (
            match["unit"].translate(equivalents) != unit
            or match["relation"].translate(equivalents) != relation
            or not same_value
            or (
                match["compound"]
                and "compound_id" in row
                and match["compound"] != str(row["compound_id"])
            )
        ):
            errors.append(f"{match[0]}: expected {match['id']} {relation} {row[value_col]} {unit}")
    return errors


class _VisibleHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def visible_html(markup: str) -> str:
    """Read visible paragraphs, table cells and captions without matching attributes or CSS."""
    parser = _VisibleHTML()
    parser.feed(markup)
    parser.close()
    return " ".join(parser.parts)
