"""Which typical traffic profile a calendar date uses.

There are three day types: weekday, saturday and sunday. Public holidays drive like a Sunday. The list below covers the
Azerbaijani non-working days we know for Dec 2026 - 2027 (religious holidays
move every year, and days off are sometimes shifted by government decree):
check the official calendar and add more with `traffic.holidays` in the config.
"""
from __future__ import annotations

from datetime import date

DAY_TYPES = ("weekday", "saturday", "sunday")

HOLIDAYS = frozenset({
    "2026-12-31",                                   # Solidarity Day of World Azerbaijanis
    "2027-01-01", "2027-01-02",                     # New Year
    "2027-03-08",                                   # Women's Day
    "2027-03-09", "2027-03-10",                     # Ramazan bayram (approximate)
    "2027-03-20", "2027-03-21", "2027-03-22", "2027-03-23", "2027-03-24", "2027-03-25",  # Novruz
    "2027-05-09",                                   # Victory over Fascism
    "2027-05-16", "2027-05-17",                     # Gurban bayram (approximate)
    "2027-05-28",                                   # Independence Day
    "2027-06-15",                                   # National Salvation Day
    "2027-06-26",                                   # Armed Forces Day
    "2027-11-08", "2027-11-09",                     # Victory Day, State Flag Day
    "2027-12-31",
})


def day_type(d: date | str, holidays=()) -> str:
    """'weekday', 'saturday' or 'sunday' (holidays count as sunday)."""
    d = date.fromisoformat(d) if isinstance(d, str) else d
    if d.isoformat() in HOLIDAYS or d.isoformat() in {str(h) for h in holidays}:
        return "sunday"
    return {5: "saturday", 6: "sunday"}.get(d.weekday(), "weekday")
