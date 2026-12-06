"""Thai public holidays in the data week, from Google Calendar's public iCal feed.

Source: "Holidays in Thailand" (en.th#holiday@group.v.calendar.google.com), no key.
Nager.Date has no Thai data (HTTP 204), so it is not used.

Output: data/external/holidays.parquet, contract HOLIDAYS (docs/data_dictionary.md):
one row per public holiday from 2026-08-25 to 2026-08-31. No holiday is expected
in that week, so the file is probably empty (0 rows) but always has both columns.
Observances (e.g. Mother's Day events marked "Observance") are not holidays.

`date` is a naive calendar date (the one non-tz column). Join it like this:
    f["is_holiday"] = f["captured_at"].dt.tz_localize(None).dt.normalize().isin(h["date"])

Run:  python -m bkk_cctv.scrape.holidays
"""
import re

import pandas as pd

from bkk_cctv.config import load_config
from bkk_cctv.log import get_logger
from bkk_cctv.schemas import DATA_FIRST_DAY, DATA_LAST_DAY, HOLIDAYS, check_columns

log = get_logger("scrape")

ICAL_URL = ("https://calendar.google.com/calendar/ical/"
            "en.th%23holiday%40group.v.calendar.google.com/public/basic.ics")
FIRST_DAY = pd.Timestamp(DATA_FIRST_DAY)
LAST_DAY = pd.Timestamp(DATA_LAST_DAY)


def fetch_raw() -> str:
    import requests  # here, not at the top: the parsers work without requests installed

    r = requests.get(ICAL_URL, timeout=60)
    r.raise_for_status()
    return r.text


def _field(event: str, name: str) -> str | None:
    """Value of an iCal property, ignoring parameters (DTSTART;VALUE=DATE:...)."""
    m = re.search(rf"^{name}(?:;[^:\n]*)?:(.*)$", event, flags=re.MULTILINE)
    return m.group(1).strip() if m else None


_ESCAPES = {"\\\\": "\\", "\\;": ";", "\\,": ",", "\\n": " ", "\\N": " "}


def _unescape(value: str) -> str:
    """Undo iCal TEXT escaping (RFC 5545 §3.3.11) in one pass; newlines become spaces."""
    return re.sub(r"\\[\\;,nN]", lambda m: _ESCAPES[m.group(0)], value).strip()


def _days(start: str, end: str | None) -> pd.DatetimeIndex:
    """Every day an all-day event covers. DTEND is exclusive; no DTEND = one day."""
    first = pd.Timestamp(start[:8])
    last = pd.Timestamp(end[:8]) - pd.Timedelta(days=1) if end else first
    return pd.date_range(first, max(first, last), freq="D")


def parse_ics(text: str) -> pd.DataFrame:
    """Every public holiday in the feed -> date (naive midnight), name.

    One row per day: a multi-day event gives one row for each day it covers, and
    holidays sharing a date are joined into one name ("A / B") so `date` stays unique.
    """
    # Unfold continuation lines (RFC 5545: CRLF + space/tab continues the previous line)
    text = re.sub(r"\r?\n[ \t]", "", text).replace("\r\n", "\n")
    rows = []
    for event in text.split("BEGIN:VEVENT")[1:]:
        event = event.split("END:VEVENT")[0]
        start, name = _field(event, "DTSTART"), _field(event, "SUMMARY")
        if not start or not name:
            continue
        # Google marks each event "Public holiday" or "Observance" in DESCRIPTION
        if "public holiday" not in _unescape(_field(event, "DESCRIPTION") or "").lower():
            continue
        name = _unescape(name)
        rows += [{"date": day, "name": name} for day in _days(start, _field(event, "DTEND"))]
    df = pd.DataFrame(rows, columns=HOLIDAYS)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["name"] = df["name"].astype(str)
    df = (df.drop_duplicates()
            .groupby("date", as_index=False, sort=True)["name"]
            .agg(" / ".join))
    df["date"] = df["date"].astype("datetime64[ns]")
    return df[HOLIDAYS].reset_index(drop=True)


def in_data_week(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["date"].between(FIRST_DAY, LAST_DAY)].reset_index(drop=True)
    check_columns(df, HOLIDAYS, "holidays")
    return df


def fetch() -> pd.DataFrame:
    every = parse_ics(fetch_raw())
    if every.empty:
        raise ValueError("holidays: no public holiday parsed from the feed (format changed?)")
    df = in_data_week(every)
    log.info("holidays: %d public holidays in the feed (%s to %s), %d in %s–%s",
             len(every), every["date"].min().date(), every["date"].max().date(),
             len(df), FIRST_DAY.date(), LAST_DAY.date())
    return df


def save(df: pd.DataFrame) -> None:
    cfg = load_config()
    path = cfg["paths"]["external"] / "holidays.parquet"
    df.to_parquet(path, index=False)
    log.info("saved %s", path)


if __name__ == "__main__":
    save(fetch())
