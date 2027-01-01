from __future__ import annotations

from datetime import date, datetime, timedelta


def period_date(now: datetime, reset_hour: int) -> date:
    """Context file date for the moment now.

    A period starts at reset_hour and carries the date of its start. For
    example, Dec 29 03:59 belongs to 2026-12-28, while Dec 29 04:00 already
    belongs to 2026-12-29.
    """
    return (now - timedelta(hours=reset_hour)).date()


def next_reset_at(now: datetime, reset_hour: int) -> datetime:
    target = now.replace(hour=reset_hour, minute=0, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return target
