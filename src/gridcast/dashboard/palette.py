"""The dashboard's colours by role (m6_plan.md §4, step 2 question round): the dataviz
guidance's validated reference palette, light and dark.

Checked with the guidance's validator (``validate_palette.js``) on 2026-11-28; every check
passed:

* the interval bands, an ordinal one-hue ramp, outermost (95%) nearest the surface:
  light ``#84b9f3,#519ced,#2370cd`` (light end 2.06:1), dark ``#1757ac,#257de0,#6aabf1``
  (2.51:1 on ``#191919``);
* the price baselines, categorical slots 1-2: light ``#257de0,#f47230`` (worst CVD ΔE 26.6,
  normal 35.2; the orange is 2.88:1 on white, a WARN whose relief is the legend and the
  table view, both present); dark ``#338ced,#e76624`` (27.5, 33.3);
* the contribution signs, the diverging poles blue and red: light ``#257de0,#ec4647``
  (23.1, 34.2), dark ``#338ced,#eb6263`` (20.7, 30.7).

The demand point forecast takes slot 2 (orange), so it stands apart from both the blue
bands under it and the actuals: a dark blue point line was hard to tell from the ink line
when rendered (2026-11-28). Against the ink, the validator gives orange a worst CVD ΔE of
42.0 (normal 51.6) in light mode and 30.6 (34.1) in dark mode. Actuals use the text inks
(primary for what is known at *t*, secondary and dashed for the hindsight layer). The
anomaly tiers use the fixed status colours, always with a text label and a distinct marker
symbol. Text never wears a series colour.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Palette:
    mode: str
    surface: str
    ink: str  # primary text ink: known actuals
    ink_secondary: str  # secondary ink: hindsight, open alerts, axis text
    grid: str
    axis: str
    band95: str
    band80: str
    band50: str
    point: str  # the demand point forecast: slot 2, apart from the blue bands and the ink
    series1: str  # price persistence
    series2: str  # price median profile
    lowers: str  # a negative contribution
    raises: str  # a positive contribution
    notable: str  # status "warning"
    severe: str  # status "critical"


LIGHT = Palette(
    mode="light",
    surface="#ffffff",
    ink="#191919",
    ink_secondary="#666666",
    grid="#e7e7e7",
    axis="#c2c2c2",
    band95="#84b9f3",
    band80="#519ced",
    band50="#2370cd",
    point="#f47230",
    series1="#257de0",
    series2="#f47230",
    lowers="#257de0",
    raises="#ec4647",
    notable="#fbb315",
    severe="#dc3c3d",
)

DARK = Palette(
    mode="dark",
    surface="#191919",
    ink="#efefef",
    ink_secondary="#9c9c9c",
    grid="#303030",
    axis="#474747",
    band95="#1757ac",
    band80="#257de0",
    band50="#6aabf1",
    point="#e76624",
    series1="#338ced",
    series2="#e76624",
    lowers="#338ced",
    raises="#eb6263",
    notable="#fbb315",
    severe="#dc3c3d",
)


def for_mode(mode: str | None) -> Palette:
    """The palette of Streamlit's active theme (``st.context.theme.type``); light if unknown."""
    return DARK if mode == "dark" else LIGHT
