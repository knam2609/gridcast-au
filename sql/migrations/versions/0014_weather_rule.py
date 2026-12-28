"""M7: the live weather rule's 9-hour minimum, and the two runs stored too early
(docs/plans/m7_plan.md §1, "Decided in step 6's second question round").

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-28
"""

from __future__ import annotations

from gridcast.database.migrations import run_sql_file

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_sql_file("0014_weather_rule.up.sql")


def downgrade() -> None:
    run_sql_file("0014_weather_rule.down.sql")
