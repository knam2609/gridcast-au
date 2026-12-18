"""M7: the as-received and official data layers, the fetch logs and the GFS run listings
(docs/plans/m7_plan.md §2.2 and §1, "Decided in step 2").

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-19
"""

from __future__ import annotations

from gridcast.database.migrations import run_sql_file

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_sql_file("0010_live_layers.up.sql")


def downgrade() -> None:
    run_sql_file("0010_live_layers.down.sql")
