"""M7 step 2: the current dispatch reports' listing and NEM days."""

from __future__ import annotations

import pandas as pd

from gridcast.live.dispatch import nem_day, parse_current_listing

PAGE = "https://nemweb.com.au/Reports/Current/DispatchIS_Reports/"
_FILES = (
    "PUBLIC_DISPATCHIS_202612190000_0000000512345678.zip",
    "PUBLIC_DISPATCHIS_202612182355_0000000512345600.zip",
)
LISTING = (
    '<pre><A HREF="/Reports/Current/">[To Parent Directory]</A><br><br>\n'
    + "".join(
        f"Friday, December 18, 2026 11:56 PM 25034\n"
        f'<A HREF="/Reports/Current/DispatchIS_Reports/{f}">{f}</A><br>\n'
        for f in _FILES
    )
    + '<A HREF="/Reports/Current/DispatchIS_Reports/CURRENTDAY.zip">x</A>\n</pre>\n'
)


def test_current_listing_is_sorted_by_interval_end_in_utc() -> None:
    files = parse_current_listing(LISTING, PAGE)
    assert [f.interval_end for f in files] == [
        pd.Timestamp("2026-12-18 13:55", tz="UTC"),
        pd.Timestamp("2026-12-18 14:00", tz="UTC"),
    ]
    assert files[0].url == PAGE + "PUBLIC_DISPATCHIS_202612182355_0000000512345600.zip"
    archive = files[1].archive_file()
    # cached by the NEM month of its interval end
    assert (archive.year, archive.month, archive.source_dir) == (2026, 12, "nemweb_current")


def test_nem_day_holds_the_interval_ending_at_midnight() -> None:
    ends = pd.DatetimeIndex(["2026-09-30 14:00", "2026-09-30 14:05", "2026-10-01 14:00"], tz="UTC")
    assert [str(d) for d in nem_day(ends)] == ["2026-09-30", "2026-10-01", "2026-10-01"]
