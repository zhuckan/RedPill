"""OHLCV-данные с локальным кэшем в SQLite (spot, Binance)."""
from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import requests

from config import settings

logger = logging.getLogger(__name__)


@dataclass
class Candle:
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    taker_buy_volume: float = 0.0  # агрессивные покупки (для CVD)


def _db() -> sqlite3.Connection:
    Path(settings.CANDLES_CACHE_DB).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.CANDLES_CACHE_DB)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS candles (
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            ts INTEGER NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            taker_buy_volume REAL NOT NULL DEFAULT 0,
            fetched_at INTEGER NOT NULL,
            PRIMARY KEY (symbol, timeframe, ts)
        )
        """
    )
    # Миграция: добавляем колонку для старых баз
    cols = {r[1] for r in conn.execute("PRAGMA table_info(candles)").fetchall()}
    if "taker_buy_volume" not in cols:
        conn.execute("ALTER TABLE candles ADD COLUMN taker_buy_volume REAL NOT NULL DEFAULT 0")
    conn.commit()
    return conn


def _fetch_from_binance(symbol: str, timeframe: str, limit: int, futures: bool = False) -> List[Candle]:
    base = "https://fapi.binance.com/fapi/v1/klines" if futures else settings.BINANCE_KLINES_URL
    params = {"symbol": f"{symbol.upper()}USDT", "interval": timeframe, "limit": limit}
    try:
        resp = requests.get(base, params=params, timeout=10)
        resp.raise_for_status()
        raw = resp.json()
    except Exception as e:
        logger.warning("Binance klines %s/%s failed: %s", symbol, timeframe, e)
        return []
    out: List[Candle] = []
    for row in raw:
        try:
            out.append(
                Candle(
                    ts=int(row[0]),
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                    volume=float(row[5]),
                    taker_buy_volume=float(row[9]) if len(row) > 9 else 0.0,
                )
            )
        except (IndexError, ValueError):
            continue
    return out


def _save(symbol: str, timeframe: str, candles: List[Candle]) -> None:
    if not candles:
        return
    conn = _db()
    try:
        now = int(time.time())
        conn.executemany(
            """
            INSERT OR REPLACE INTO candles
            (symbol, timeframe, ts, open, high, low, close, volume, taker_buy_volume, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (symbol.upper(), timeframe, c.ts, c.open, c.high, c.low, c.close,
                 c.volume, c.taker_buy_volume, now)
                for c in candles
            ],
        )
        conn.commit()
    finally:
        conn.close()


def _load(symbol: str, timeframe: str, limit: int):
    conn = _db()
    try:
        rows = conn.execute(
            """SELECT ts, open, high, low, close, volume, taker_buy_volume, fetched_at
               FROM candles WHERE symbol=? AND timeframe=? ORDER BY ts DESC LIMIT ?""",
            (symbol.upper(), timeframe, limit),
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return [], 0
    candles = [
        Candle(ts=r[0], open=r[1], high=r[2], low=r[3], close=r[4],
               volume=r[5], taker_buy_volume=r[6])
        for r in reversed(rows)
    ]
    return candles, int(rows[0][7])


def get_candles(symbol: str, timeframe: str, limit: Optional[int] = None,
                force_refresh: bool = False, futures: bool = False) -> List[Candle]:
    limit = limit or settings.CANDLE_LIMIT
    cached, fetched_at = _load(symbol, timeframe, limit)
    ttl = settings.CANDLE_CACHE_TTL_SECONDS.get(timeframe, 3600)
    if (not force_refresh and cached and (time.time() - fetched_at) < ttl
            and len(cached) >= limit * 0.9):
        return cached
    fresh = _fetch_from_binance(symbol, timeframe, limit, futures=futures)
    if fresh:
        _save(symbol, timeframe, fresh)
        return fresh
    if cached:
        logger.info("Binance down, using cache %s/%s (%d)", symbol, timeframe, len(cached))
        return cached
    return []


def get_all_candles(symbol: str) -> Dict[str, List[Candle]]:
    return {tf: get_candles(symbol, tf) for tf in settings.CANDLE_TIMEFRAMES}


def candles_to_dicts(candles: List[Candle]) -> List[Dict[str, float]]:
    return [asdict(c) for c in candles]