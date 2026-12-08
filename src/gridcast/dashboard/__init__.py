"""The GridCast-AU dashboard (milestone 6, docs/plans/m6_plan.md): a client of the M5 API.

It imports nothing else from ``gridcast`` (``tests/unit/test_dashboard_package.py`` enforces
this), so the public app needs only the ``dashboard`` dependency group: Streamlit, Plotly
and httpx, pinned in ``dashboard/requirements.txt``.
"""
