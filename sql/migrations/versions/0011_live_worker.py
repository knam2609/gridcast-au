"""M7: the live worker's ticks (docs/plans/m7_plan.md §2.1 and §1, "Decided in step 4").

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-21
"""

from __future__ import annotations

from gridcast.database.migrations import run_sql_file

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_sql_file("0011_live_worker.up.sql")


def downgrade() -> None:
    run_sql_file("0011_live_worker.down.sql")
