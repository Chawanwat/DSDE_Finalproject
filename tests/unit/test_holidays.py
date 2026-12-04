"""holidays.parse_ics on a small fake iCal feed (no network)."""
from bkk_cctv.schemas import HOLIDAYS
from bkk_cctv.scrape import holidays

ICS = "\r\n".join([
    "BEGIN:VCALENDAR",
    "BEGIN:VEVENT",
    "DTSTART;VALUE=DATE:20260812",
    "DTEND;VALUE=DATE:20260813",
    "SUMMARY:The Queen Mother's Birthday",
    "DESCRIPTION:Public holiday",
    "END:VEVENT",
    "BEGIN:VEVENT",
    "DTSTART;VALUE=DATE:20260827",
    "SUMMARY:Made-up Holi",          # folded line: continues on the next one
    " day",
    "DESCRIPTION:Public holi",
    " day",
    "END:VEVENT",
    "BEGIN:VEVENT",
    "DTSTART;VALUE=DATE:20260828",
    "SUMMARY:Some Observance",
    "DESCRIPTION:Observance\\nTo hide observances, go to Google Calendar Settings",
    "END:VEVENT",
    "END:VCALENDAR",
])


def test_parse_keeps_public_holidays_only():
    df = holidays.parse_ics(ICS)
    assert list(df.columns) == HOLIDAYS
    assert df["name"].tolist() == ["The Queen Mother's Birthday", "Made-up Holiday"]
    assert str(df["date"].dtype) == "datetime64[ns]"   # naive: no tz
    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-08-12", "2026-08-27"]


def test_data_week_filter():
    df = holidays.in_data_week(holidays.parse_ics(ICS))
    assert df["name"].tolist() == ["Made-up Holiday"]


def test_empty_week_keeps_columns_and_dtype():
    real_like = ICS.replace("20260827", "20260901")
    df = holidays.in_data_week(holidays.parse_ics(real_like))
    assert df.empty and list(df.columns) == HOLIDAYS
    assert str(df["date"].dtype) == "datetime64[ns]"


def _event(start: str, name: str, end: str | None = None) -> str:
    lines = ["BEGIN:VEVENT", f"DTSTART;VALUE=DATE:{start}"]
    if end:
        lines.append(f"DTEND;VALUE=DATE:{end}")
    return "\r\n".join([*lines, f"SUMMARY:{name}", "DESCRIPTION:Public holiday", "END:VEVENT"])


def test_ical_text_escapes_are_undone():
    df = holidays.parse_ics(_event("20260101", r"A\; B\, C \\ D\nE"))
    assert df["name"].tolist() == [r"A; B, C \ D E"]


def test_multi_day_event_gives_one_row_per_day():
    df = holidays.parse_ics(_event("20260413", "Songkran", end="20260416"))  # DTEND exclusive
    assert df["date"].dt.strftime("%d").tolist() == ["13", "14", "15"]
    assert set(df["name"]) == {"Songkran"}


def test_holidays_on_the_same_date_are_joined():
    ics = "\r\n".join([_event("20260601", "First"), _event("20260601", "Second"),
                       _event("20260601", "First")])  # exact repeat is not doubled
    df = holidays.parse_ics(ics)
    assert len(df) == 1 and df["name"].iat[0] == "First / Second"
    assert str(df["date"].dtype) == "datetime64[ns]"
