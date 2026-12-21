"""Names shown for provisions. Kept apart from the parser so the API doesn't load the PDF library for them."""
from __future__ import annotations


def schedule_label(number: str) -> str:
    """'seventh' → 'Seventh Schedule'; 'first-303' (a row of the BNSS table) → 'First Schedule entry for BNS section 303'."""
    name, _, row = number.partition("-")
    extra = {"": "", "notes": " explanatory notes", "other": " entry for offences against other laws"}
    return f"{name.title()} Schedule" + extra.get(row, f" entry for BNS section {row}")
