"""NYSE trading sessions since 1990: weekdays less exchange holidays and special closures."""
from datetime import date, timedelta

import pandas as pd
from dateutil.easter import easter

SPECIAL_CLOSURES = ("1994-04-27", "2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11",
                    "2007-01-02", "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09")  # mourning days, 9/11, Sandy


def _weekday(year, month, weekday, n):
    """The n-th given weekday of a month (n = -1: the last)."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(day):
    """Saturday holidays close the Friday before, Sunday holidays the Monday after."""
    return day - timedelta(days=1) if day.weekday() == 5 else day + timedelta(days=1) if day.weekday() == 6 else day


def nyse_holidays(first_year, last_year):
    days = [pd.Timestamp(d) for d in SPECIAL_CLOSURES]
    for y in range(first_year, last_year + 1):
        new_year = date(y, 1, 1)
        if new_year.weekday() != 5:  # a Saturday New Year's Day is not observed on the Friday before
            days.append(_observed(new_year))
        if y >= 1998:
            days.append(_weekday(y, 1, 0, 3))      # Martin Luther King Jr. Day
        days += [_weekday(y, 2, 0, 3), easter(y) - timedelta(days=2), _weekday(y, 5, 0, -1),  # Presidents, Good Friday, Memorial
                 _observed(date(y, 7, 4)), _weekday(y, 9, 0, 1), _weekday(y, 11, 3, 4), _observed(date(y, 12, 25))]
        if y >= 2022:
            days.append(_observed(date(y, 6, 19)))  # Juneteenth
    return pd.DatetimeIndex(sorted(set(pd.Timestamp(d) for d in days)))


def trading_sessions(start, end):
    days = pd.bdate_range(start, end)
    return days.difference(nyse_holidays(days[0].year, days[-1].year))
