"""Fixed-date holidays relevant to a hospital in Guwahati (Assam).

Only holidays that fall on the same date every year are included. Festivals whose date moves
with the lunar calendar (Eid, Diwali, Durga Puja) are not covered, so the flag is incomplete by
design: it is a cheap signal, and the backtest decides whether the model benefits from it.
"""

from __future__ import annotations

import pandas as pd

FIXED_HOLIDAYS: frozenset[tuple[int, int]] = frozenset(
    {
        (1, 14),   # Bhogali Bihu
        (1, 15),   # Magh Bihu
        (1, 26),   # Republic Day
        (4, 14),   # Bohag Bihu, day 1
        (4, 15),   # Bohag Bihu, day 2
        (5, 1),    # Labour Day
        (8, 15),   # Independence Day
        (10, 2),   # Gandhi Jayanti
        (10, 17),  # Kati Bihu
        (12, 25),  # Christmas
    }
)


_HOLIDAY_KEYS = frozenset(month * 100 + day for month, day in FIXED_HOLIDAYS)


def is_holiday(dates: pd.Series) -> pd.Series:
    """1 when the date is a fixed-date holiday, else 0 (NaT counts as 0)."""
    keys = dates.dt.month * 100 + dates.dt.day
    return keys.isin(_HOLIDAY_KEYS).astype(int)
