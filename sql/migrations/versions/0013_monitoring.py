"""M7: the alarms and the daily monitoring metrics
(docs/plans/m7_plan.md §2.5; step 5b).

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-23
"""

from __future__ import annotations

from gridcast.database.migrations import run_sql_file

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_sql_file("0013_monitoring.up.sql")


def downgrade() -> None:
    run_sql_file("0013_monitoring.down.sql")
