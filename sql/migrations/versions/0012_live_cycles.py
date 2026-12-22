"""M7: what the live cycles publish: the post split, post_quantiles and live_cycles
(docs/plans/m7_plan.md §2.1, §2.2; step 4c).

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-21
"""

from __future__ import annotations

from gridcast.database.migrations import run_sql_file

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_sql_file("0012_live_cycles.up.sql")


def downgrade() -> None:
    run_sql_file("0012_live_cycles.down.sql")
