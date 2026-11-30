"""Деривативные метрики: CVD, taker delta, weighted funding, OI.

Воспроизводит ключевые метрики CoinGlass бесплатно через Binance API:
- CVD (Cumulative Volume Delta) = cumsum(taker_buy - taker_sell)
- Aggregated Spot CVD  — по spot-свечам
- Bid/Ask Delta        — то же для futures (агрессивные buy vs sell)
- Funding Rate (weighted by OI)
- Open Interest + 24h изменение
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import requests

from config import settings
from core.candles import Candle, get_candles

logger = logging.getLogger(__name__)


def _cvd_series(candles: List[Candle]) -> List[float]:
    """Накопительная дельта объёма (taker buy - taker sell)."""
    cvd = 0.0
    out = []
    for c in candles:
        # taker_sell = total volume - taker_buy (все сделки = buy + sell)
        taker_sell = max(c.volume - c.taker_buy_volume, 0.0)
        cvd += (c.taker_buy_volume - taker_sell)
        out.append(cvd)
    return out


def _cvd_summary(candles: List[Candle], label: str) -> Dict[str, object]:
    if not candles:
        return {"label": label, "available": False}
    series = _cvd_series(candles)
    if len(series) < 24:
        return {"label": label, "available": False}
    cvd_now = series[-1]
    cvd_24h_ago = series[-24]
    change_24h = cvd_now - cvd_24h_ago
    slope = "растёт" if change_24h > 0 else ("падает" if change_24h < 0 else "флэт")
    trend = "up" if cvd_now > sum(series[-48:]) / max(len(series[-48:]), 1) else "down"
    return {
        "label": label,
        "available": True,
        "cvd_now": round(cvd_now, 2),
        "cvd_24h_change": round(change_24h, 2),
        "slope_24h": slope,
        "trend_48h": trend,
    }


def _fetch_oi(symbol: str) -> Dict[str, float]:
    """OI (USD) + 24h изменение с Binance Futures."""
    url = settings.BINANCE_OI_URL
    params = {"symbol": f"{symbol.upper()}USDT", "period": "1d", "limit": 2}
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        if len(data) < 2:
            return {"value": 0.0, "chg_24h": 0.0}
        current = float(data[-1]["sumOpenInterestValue"])
        previous = float(data[-2]["sumOpenInterestValue"])
        chg = ((current - previous) / previous) * 100 if previous else 0.0
        return {"value": current, "chg_24h": chg}
    except Exception as e:
        logger.warning("OI %s failed: %s", symbol, e)
        return {"value": 0.0, "chg_24h": 0.0}


def _fetch_funding(symbol: str) -> Optional[float]:
    """Текущая ставка фандинга в % (не часовая, а ставка)."""
    params = {"symbol": f"{symbol.upper()}USDT"}
    try:
        r = requests.get(settings.BINANCE_FUNDING_URL, params=params, timeout=10)
        r.raise_for_status()
        return float(r.json().get("lastFundingRate", 0)) * 100
    except Exception as e:
        logger.warning("Funding %s failed: %s", symbol, e)
        return None


def get_derivatives_snapshot(symbol: str) -> Dict[str, object]:
    """Полный деривативный снимок по символу."""
    try:
        spot_1h = get_candles(symbol, "1h", limit=96)
        futures_1h = get_candles(symbol, "1h", limit=96, futures=True)
    except Exception as e:
        logger.error("Derivatives candles failed: %s", e)
        spot_1h, futures_1h = [], []

    spot_cvd = _cvd_summary(spot_1h, "Spot CVD (1h)")
    fut_cvd = _cvd_summary(futures_1h, "Futures Delta (1h)")

    oi = _fetch_oi(symbol)
    funding = _fetch_funding(symbol)
    weighted_funding = (funding / 100) * oi["value"] if funding is not None and oi["value"] else None

    return {
        "symbol": symbol.upper(),
        "spot_cvd": spot_cvd,
        "futures_delta": fut_cvd,
        "open_interest_usd": round(oi["value"], 2),
        "open_interest_chg_24h_pct": round(oi["chg_24h"], 2),
        "funding_rate_pct": round(funding, 5) if funding is not None else None,
        "weighted_funding": round(weighted_funding, 2) if weighted_funding is not None else None,
    }


def format_derivatives_block(derivatives: Dict[str, Dict[str, object]]) -> str:
    """Сериализация снимка для промпта."""
    lines = ["=== ДЕРИВАТИВЫ И ORDER FLOW ==="]
    for symbol, data in derivatives.items():
        if not data:
            continue
        lines.append(f"\n[{symbol}]")
        spot = data.get("spot_cvd") or {}
        if spot.get("available"):
            lines.append(
                f"  Spot CVD: {spot['cvd_now']} ({spot['slope_24h']} за 24ч, "
                f"изм.={spot['cvd_24h_change']}, тренд48ч={spot['trend_48h']})"
            )
        fut = data.get("futures_delta") or {}
        if fut.get("available"):
            lines.append(
                f"  Futures Delta: {fut['cvd_now']} ({fut['slope_24h']} за 24ч, "
                f"изм.={fut['cvd_24h_change']}, тренд48ч={fut['trend_48h']})"
            )
        lines.append(
            f"  OI: ${data['open_interest_usd']:,.0f} "
            f"({data['open_interest_chg_24h_pct']:+.2f}% за 24ч)"
        )
        if data.get("funding_rate_pct") is not None:
            lines.append(
                f"  Funding: {data['funding_rate_pct']}%  "
                f"Weighted funding: {data.get('weighted_funding')}"
            )
    return "\n".join(lines)