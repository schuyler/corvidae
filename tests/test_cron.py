"""Tests for the cron expression parser."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from corvidae.cron import (
    CronParseError,
    cron_description,
    next_fire,
    parse_cron,
)

TZ = ZoneInfo("America/Los_Angeles")


# --- parse_cron tests ---

def test_parse_all_stars():
    m, h, dom, mo, dow = parse_cron("* * * * *")
    assert m == set(range(0, 60))
    assert h == set(range(0, 24))
    assert dom == set(range(1, 32))
    assert mo == set(range(1, 13))
    assert dow == set(range(0, 7))


def test_parse_specific_values():
    m, h, dom, mo, dow = parse_cron("30 8 15 6 3")
    assert m == {30}
    assert h == {8}
    assert dom == {15}
    assert mo == {6}
    assert dow == {3}


def test_parse_range():
    m, h, dom, mo, dow = parse_cron("0-10 8-10 * * *")
    assert m == set(range(0, 11))
    assert h == set(range(8, 11))


def test_parse_step():
    m, h, dom, mo, dow = parse_cron("*/15 * * * *")
    assert m == {0, 15, 30, 45}


def test_parse_range_with_step():
    m, h, dom, mo, dow = parse_cron("10-30/5 * * * *")
    assert m == {10, 15, 20, 25, 30}


def test_parse_list():
    m, h, dom, mo, dow = parse_cron("0,15,30,45 * * * *")
    assert m == {0, 15, 30, 45}


def test_parse_mixed():
    m, h, dom, mo, dow = parse_cron("0,30 9-17 * * 1-5")
    assert m == {0, 30}
    assert h == set(range(9, 18))
    assert dow == {1, 2, 3, 4, 5}


def test_parse_invalid_field_count():
    with pytest.raises(CronParseError, match="expected 5 fields"):
        parse_cron("* * * *")


def test_parse_invalid_field_count_too_many():
    with pytest.raises(CronParseError, match="expected 5 fields"):
        parse_cron("* * * * * *")


def test_parse_out_of_range_minute():
    with pytest.raises(CronParseError, match="out of range"):
        parse_cron("60 * * * *")


def test_parse_out_of_range_hour():
    with pytest.raises(CronParseError, match="out of range"):
        parse_cron("* 24 * * *")


def test_parse_out_of_range_day():
    with pytest.raises(CronParseError, match="out of range"):
        parse_cron("* * 32 * *")


def test_parse_out_of_range_month():
    with pytest.raises(CronParseError, match="out of range"):
        parse_cron("* * * 13 *")


def test_parse_sunday_as_seven():
    """7 is Sunday, as in every other cron (#813)."""
    assert parse_cron("0 9 * * 7")[4] == {0}
    assert parse_cron("0 9 * * 0")[4] == {0}


def test_parse_out_of_range_dow():
    with pytest.raises(CronParseError, match="out of range"):
        parse_cron("* * * * 8")


def test_parse_non_numeric():
    with pytest.raises(CronParseError, match="invalid value"):
        parse_cron("abc * * * *")


def test_parse_negative_value():
    # "-1" is parsed as a range with an empty start, which is invalid.
    with pytest.raises(CronParseError, match="invalid range"):
        parse_cron("-1 * * * *")


def test_parse_empty_field():
    with pytest.raises(CronParseError):
        parse_cron(", * * * *")


def test_parse_invalid_step():
    with pytest.raises(CronParseError, match="invalid step"):
        parse_cron("*/abc * * * *")


def test_parse_zero_step():
    with pytest.raises(CronParseError, match="step must be >= 1"):
        parse_cron("*/0 * * * *")


def test_parse_range_reversed():
    with pytest.raises(CronParseError, match="range start > end"):
        parse_cron("10-5 * * * *")


# --- next_fire tests ---

def _dt(y, mo, d, h, mi, tz=TZ):
    return datetime(y, mo, d, h, mi, tzinfo=tz)


def test_next_fire_every_minute():
    cron = parse_cron("* * * * *")
    after = _dt(2026, 11, 12, 10, 30)
    result = next_fire(cron, after, TZ)
    assert result == _dt(2026, 11, 12, 10, 31)


def test_next_fire_specific_time():
    cron = parse_cron("30 8 * * *")  # 08:30 daily
    after = _dt(2026, 11, 12, 9, 0)  # past 08:30 today
    result = next_fire(cron, after, TZ)
    assert result == _dt(2026, 11, 13, 8, 30)  # tomorrow


def test_next_fire_specific_time_before():
    cron = parse_cron("30 8 * * *")  # 08:30 daily
    after = _dt(2026, 11, 12, 7, 0)  # before 08:30 today
    result = next_fire(cron, after, TZ)
    assert result == _dt(2026, 11, 12, 8, 30)  # today


def test_next_fire_weekday():
    cron = parse_cron("0 9 * * 1-5")  # 09:00 Mon-Fri
    # 2026-11-12 is a Thursday
    after = _dt(2026, 11, 12, 10, 0)  # past 09:00 on Thursday
    result = next_fire(cron, after, TZ)
    # Next weekday is Friday 2026-11-13
    assert result == _dt(2026, 11, 13, 9, 0)


def test_next_fire_weekday_on_weekend():
    cron = parse_cron("0 9 * * 1-5")  # 09:00 Mon-Fri
    # 2026-11-14 is a Saturday
    after = _dt(2026, 11, 14, 12, 0)
    result = next_fire(cron, after, TZ)
    # Next weekday is Monday 2026-11-16
    assert result == _dt(2026, 11, 16, 9, 0)


def test_next_fire_monthly():
    cron = parse_cron("0 0 1 * *")  # 00:00 on the 1st
    after = _dt(2026, 11, 15, 12, 0)
    result = next_fire(cron, after, TZ)
    assert result == _dt(2026, 12, 1, 0, 0)


def test_next_fire_yearly():
    cron = parse_cron("0 0 1 1 *")  # 00:00 Jan 1
    after = _dt(2026, 6, 15, 12, 0)
    result = next_fire(cron, after, TZ)
    assert result == _dt(2027, 1, 1, 0, 0)


def test_next_fire_strictly_after():
    cron = parse_cron("30 8 * * *")
    after = _dt(2026, 11, 12, 8, 30)  # exactly at the fire time
    result = next_fire(cron, after, TZ)
    assert result == _dt(2026, 11, 13, 8, 30)  # next day, not today


def test_next_fire_step():
    cron = parse_cron("*/15 * * * *")  # every 15 minutes
    after = _dt(2026, 11, 12, 10, 7)
    result = next_fire(cron, after, TZ)
    assert result == _dt(2026, 11, 12, 10, 15)


def test_next_fire_dom_and_dow_either():
    # Both dom and dow restricted: match if EITHER matches.
    # "0 0 1 * 1" = midnight on the 1st OR on Mondays
    cron = parse_cron("0 0 1 * 1")
    # 2026-11-12 is a Thursday. Next Monday is 2026-11-16.
    # Next 1st is 2026-12-01.
    # Monday comes first.
    after = _dt(2026, 11, 12, 12, 0)
    result = next_fire(cron, after, TZ)
    assert result == _dt(2026, 11, 16, 0, 0)  # Monday


# --- cron_description tests ---

def test_description_all_stars():
    assert cron_description("* * * * *") == "* * * * *"


def test_description_specific():
    assert cron_description("30 8 15 6 3") == "30 8 15 6 3"


def test_description_range():
    desc = cron_description("0-10 * * * *")
    assert desc.startswith("0-10")


class TestDST:
    """Regression: next_fire must not return a time in the past during
    the fall-back hour (fold reset bug)."""

    def test_fallback_hour_no_past_result(self):
        from zoneinfo import ZoneInfo
        from corvidae.cron import parse_cron, next_fire

        tz = ZoneInfo("America/Los_Angeles")
        # 2026-11-01 is the fall-back day. 01:10 PST is the second pass
        # through the repeated 01:00 hour (fold=1).
        after = datetime(2026, 11, 1, 1, 10, tzinfo=tz).replace(fold=1)

        # 30 1 * * * should fire at 01:30 PDT (the first 01:30, fold=0)
        # which is ~40 min in the past. The fix must skip it and return
        # a time strictly after `after`.
        cron = parse_cron("30 1 * * *")
        result = next_fire(cron, after, tz)
        # Compare in UTC: the wall-clock comparison (result > after) is the
        # same one the guard uses, so it passes on a result 40 min in the past.
        assert result.astimezone(UTC) > after.astimezone(UTC), (
            f"next_fire returned {result} which is not after {after} (UTC)"
        )

    def test_fallback_hour_every_20min(self):
        from zoneinfo import ZoneInfo
        from corvidae.cron import parse_cron, next_fire

        tz = ZoneInfo("America/Los_Angeles")
        after = datetime(2026, 11, 1, 1, 10, tzinfo=tz).replace(fold=1)

        # */20 * * * * should not return 01:20 PDT (fold=0, in the past).
        cron = parse_cron("*/20 * * * *")
        result = next_fire(cron, after, tz)
        assert result.astimezone(UTC) > after.astimezone(UTC), (
            f"next_fire returned {result} which is not after {after} (UTC)"
        )

    def test_spring_forward_still_works(self):
        from zoneinfo import ZoneInfo
        from corvidae.cron import parse_cron, next_fire

        tz = ZoneInfo("America/Los_Angeles")
        # 2026-03-08 is the spring-forward day. 01:30 PST.
        after = datetime(2026, 3, 8, 1, 30, tzinfo=tz)

        # 30 2 * * * should fire at 03:30 PDT (10:30Z), not 02:30 (which doesn't exist).
        cron = parse_cron("30 2 * * *")
        result = next_fire(cron, after, tz)
        assert result > after
        # 02:30 doesn't exist on spring-forward day; the next valid 02:30
        # is on the following day (2026-03-09).
        assert result.day == 9, f"expected day 9, got {result.day}"
        assert result.hour == 2, f"expected hour 2, got {result.hour}"


def test_spring_forward_skips_the_hour_that_does_not_exist():
    """#813: 02:30 does not exist that day, so the job waits a day."""
    tz = ZoneInfo("America/New_York")
    after = datetime(2026, 3, 8, 1, 0, tzinfo=tz)

    fire = next_fire(parse_cron("30 2 * * *"), after, tz)

    assert (fire.year, fire.month, fire.day, fire.hour, fire.minute) == (2026, 3, 9, 2, 30)


def test_the_search_starts_a_minute_after_the_real_time_across_a_fall_back():
    """#813: the start must not be an hour early, which the guard would hide."""
    from corvidae.cron import _search_start

    tz = ZoneInfo("America/New_York")
    # 01:10 EST, the second 01:10 (fold=1), is 06:10Z.
    after = datetime(2026, 11, 1, 1, 10, tzinfo=tz, fold=1)

    start = _search_start(after)

    assert start == datetime(2026, 11, 1, 6, 11, tzinfo=UTC)


class TestNextFireWallClockSkips:
    """#1251: the hour and day skips step wall-clock targets into UTC.

    The arithmetic resets `fold`, so correctness must not ride on a carried
    flag: the loop re-derives local fields fresh each iteration and the guard
    compares real time. These cases pin the exact instants the skips produce
    across DST, recorded from main 028e8025 with the invariance harness
    (scratch/cron-harness.py, run 2026-12-09 16:48:34 PST — 16 cases, all
    matching hand expectations). A future change that moves any pinned
    instant is a behaviour change, not a refactor.
    """

    def test_fallback_first_pass(self):
        tz = ZoneInfo("America/Los_Angeles")
        after = datetime(2026, 10, 31, 23, 0, tzinfo=tz)
        r = next_fire(parse_cron("30 1 * * *"), after, tz)
        assert r.isoformat() == "2026-11-01T01:30:00-07:00"
        assert r.fold == 0
        assert r.astimezone(UTC).isoformat() == "2026-11-01T08:30:00+00:00"

    def test_fallback_second_pass_after_fold1_anchor(self):
        tz = ZoneInfo("America/Los_Angeles")
        after = datetime(2026, 11, 1, 1, 10, tzinfo=tz).replace(fold=1)
        r = next_fire(parse_cron("30 1 * * *"), after, tz)
        assert r.isoformat() == "2026-11-01T01:30:00-08:00"
        assert r.fold == 1
        assert r.astimezone(UTC).isoformat() == "2026-11-01T09:30:00+00:00"

    def test_spring_forward_target_skips_to_next_day(self):
        tz = ZoneInfo("America/Los_Angeles")
        after = datetime(2026, 3, 8, 1, 30, tzinfo=tz)
        r = next_fire(parse_cron("30 2 * * *"), after, tz)
        assert r.isoformat() == "2026-03-09T02:30:00-07:00"

    def test_seconds_do_not_survive_the_search_start(self):
        tz = ZoneInfo("America/Los_Angeles")
        after = datetime(2026, 10, 15, 10, 30, 45, tzinfo=tz)
        r = next_fire(parse_cron("0 * * * *"), after, tz)
        assert r.isoformat() == "2026-10-15T11:00:00-07:00"

    def test_hour_skip_across_the_fallback_hour(self):
        # dom/dow both unrestricted: day_match is always true, so this walks
        # the hour skip across the repeated hour (the day skip never fires).
        tz = ZoneInfo("America/Los_Angeles")
        after = datetime(2026, 11, 1, 0, 30, tzinfo=tz)
        r = next_fire(parse_cron("0 9 * * *"), after, tz)
        assert r.isoformat() == "2026-11-01T09:00:00-08:00"
        assert r.astimezone(UTC).isoformat() == "2026-11-01T17:00:00+00:00"

    def test_day_skip_advances_to_the_restricted_day(self):
        # The case that enters the `if not day_match:` branch on its first
        # iteration: dom restricted and not matching at the anchor; dow is
        # `*`, so day_match follows dom.
        tz = ZoneInfo("America/Los_Angeles")
        after = datetime(2026, 10, 2, 10, 0, tzinfo=tz)
        r = next_fire(parse_cron("0 9 1 * *"), after, tz)
        assert r.isoformat() == "2026-11-01T09:00:00-08:00"
        assert r.fold == 0
