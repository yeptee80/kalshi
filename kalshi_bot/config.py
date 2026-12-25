
import os
from enum import Enum
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DB_PATH = Path(
    os.environ.get(
        "KALSHI_DB_PATH",
        str(PROJECT_ROOT / "data" / "kalshi.db"),
    )
).expanduser()


class TradingMode(str, Enum):
    DEMO = "demo"
    PAPER = "paper"
    LIVE = "live"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    odds_api_key: str = ""
    sports_odds_daily_credits: int = 15
    sportsdataio_api_key: str = ""

    trading_mode: TradingMode = TradingMode.PAPER

    @field_validator("trading_mode", mode="before")
    @classmethod
    def paper_only(cls, value):
        if str(value).lower() not in ("paper", "tradingmode.paper"):
            raise ValueError("This repository is locked to paper trading only")
        return TradingMode.PAPER

    @property
    def starting_balance(self) -> float:
        return 1000.0

    @property
    def protected_reserve_rate(self) -> float:
        return 0.20

    @property
    def per_trade_rate(self) -> float:
        return 0.03

    @property
    def total_open_rate(self) -> float:
        return 0.10

    @property
    def daily_loss_rate(self) -> float:
        return 0.10

    @property
    def live_trading_allowed(self) -> bool:
        return False


def get_settings() -> Settings:
    return Settings()
