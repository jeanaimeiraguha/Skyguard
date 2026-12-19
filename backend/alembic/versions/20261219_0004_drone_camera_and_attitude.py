"""Camera and attitude fields on drones.

Placing a detection on the ground needs three things the drone row did not
carry: height above launch (not above sea level), compass heading, and the
camera's horizontal field of view. Ground speed is added at the same time
because the status panel shows it and it was only in the telemetry history.

Revision ID: 0004_drone_camera
Revises: 0003_surveillance
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0004_drone_camera"
down_revision = "0003_surveillance"
branch_labels = None
depends_on = None

#: The stock value matches app.cv.projection.DEFAULT_HORIZONTAL_FOV_DEG, which
#: is a typical small-drone camera. Backfilled so existing drones can be used
#: for projection immediately instead of silently producing no map markers.
DEFAULT_FOV_DEG = 73.0


def upgrade() -> None:
    with op.batch_alter_table("drones") as batch:
        batch.add_column(sa.Column("relative_altitude_m", sa.Float(), nullable=True))
        batch.add_column(sa.Column("ground_speed_mps", sa.Float(), nullable=True))
        batch.add_column(sa.Column("heading_deg", sa.Float(), nullable=True))
        batch.add_column(sa.Column("camera_fov_deg", sa.Float(), nullable=True))

    op.execute(
        sa.text("UPDATE drones SET camera_fov_deg = :fov WHERE camera_fov_deg IS NULL").bindparams(
            fov=DEFAULT_FOV_DEG
        )
    )


def downgrade() -> None:
    with op.batch_alter_table("drones") as batch:
        batch.drop_column("camera_fov_deg")
        batch.drop_column("heading_deg")
        batch.drop_column("ground_speed_mps")
        batch.drop_column("relative_altitude_m")
