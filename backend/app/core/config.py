"""Application configuration.

All settings come from environment variables (or a local .env file) so that no
secret is ever committed to source control. Defaults are chosen so that a fresh
clone boots on SQLite with a *generated* dev secret, but the application refuses
to start in production without an explicit secret.
"""
from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Runtime -----------------------------------------------------------
    environment: Literal["dev", "test", "prod"] = "dev"
    app_name: str = "Drone Detection & Command Dashboard"
    api_prefix: str = "/api/v1"

    # --- Security ----------------------------------------------------------
    secret_key: str = Field(default="")
    jwt_algorithm: str = "HS256"
    access_token_ttl_minutes: int = 15
    refresh_token_ttl_days: int = 7
    # Argon2id parameters (OWASP 2024 guidance: >=19 MiB, t=2, p=1)
    argon2_memory_cost: int = 19456
    argon2_time_cost: int = 2
    argon2_parallelism: int = 1

    # --- CORS --------------------------------------------------------------
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # --- Database ----------------------------------------------------------
    database_url: str = f"sqlite:///{(BACKEND_DIR / 'dronearmy.db').as_posix()}"

    # --- Bootstrap admin (dev / demo convenience) ---------------------------
    bootstrap_admin_email: str = "admin@dronearmy.local"
    bootstrap_admin_password: str = "ChangeMe!2026"
    bootstrap_demo_users: bool = True

    # --- Rate limiting -----------------------------------------------------
    rate_limit_login: str = "10/minute"
    rate_limit_default: str = "240/minute"

    # --- Storage -----------------------------------------------------------
    storage_dir: Path = PROJECT_DIR / "storage"
    samples_dir: Path = PROJECT_DIR / "samples"
    tiles_dir: Path = PROJECT_DIR / "samples" / "tiles"
    max_upload_bytes: int = 512 * 1024 * 1024  # 512 MiB
    encrypt_footage_at_rest: bool = False
    footage_encryption_key: str = ""  # base64 urlsafe 32 bytes, required if above

    # --- Detection (Phase 2) ----------------------------------------------
    model_path: str = str(PROJECT_DIR / "ml" / "weights" / "yolov8n.pt")
    detection_confidence: float = 0.35
    detection_iou: float = 0.45
    detection_stride: int = 2  # analyse every Nth frame

    # --- Drone link (Phase 5) ---------------------------------------------
    heartbeat_timeout_seconds: float = 5.0
    command_ack_timeout_seconds: float = 5.0
    min_takeoff_battery_percent: int = 30

    # --- Real aircraft safety interlock ------------------------------------
    # Connecting to an actual flying aircraft is refused unless this is switched
    # on deliberately. Simulator and SITL links are unaffected: they are what the
    # system is tested and demonstrated with. The point is that no configuration
    # mistake, and no forgotten database row, can cause the software to start
    # commanding a real airframe without someone having said so on purpose.
    allow_real_aircraft: bool = False
    # Required in the request body of any command to a real aircraft. Typed by
    # the operator, so an automated client cannot send one by accident.
    real_aircraft_confirmation_phrase: str = "I CONFIRM REAL FLIGHT"

    # ArduPilot SITL, used for testing the real MAVLink code path without hardware.
    sitl_connection_uri: str = "udpin:0.0.0.0:14550"

    # How many simulated seconds pass per real second for the built-in fake
    # drone. 1.0 is real time. The demo raises it so a twenty-minute mission
    # fits into a presentation, and tests raise it so a flight finishes quickly.
    # It changes only how fast simulated time runs, never the telemetry rate,
    # and it has no effect on a real or SITL aircraft.
    simulator_time_scale: float = 1.0

    @field_validator("secret_key", mode="after")
    @classmethod
    def _require_secret(cls, v: str, info) -> str:
        if v:
            return v
        env = info.data.get("environment", "dev")
        if env == "prod":
            raise ValueError(
                "SECRET_KEY must be set explicitly when ENVIRONMENT=prod"
            )
        # Dev/test: ephemeral secret. Tokens do not survive a restart, which is
        # correct behaviour for a throwaway environment.
        return secrets.token_urlsafe(48)

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
