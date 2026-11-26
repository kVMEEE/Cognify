"""Canonical metadata, assessments and execution traces."""
from alembic import op
import sqlalchemy as sa

revision = "0001"
down_revision = None


def upgrade():
    op.create_table("records", sa.Column("id", sa.String(100), primary_key=True), sa.Column("kind", sa.String(30), nullable=False), sa.Column("owner", sa.String(100), nullable=False), sa.Column("kb_id", sa.String(100), nullable=False), sa.Column("payload", sa.JSON(), nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), nullable=False))
    for field in ["kind", "owner", "kb_id"]:
        op.create_index("ix_records_" + field, "records", [field])


def downgrade():
    op.drop_table("records")
