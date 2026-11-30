"""Сбор рыночных данных из внешних API."""
import json
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import requests

from config import settings
from core.macro_data import (
    fetch_crypto_dominance,
    fetch_economic_calendar,
    fetch_fear_and_greed,
    fetch_macro_assets,
)

logger = logging.getLogger(__name__)


def load_assets_config() -> Dict[str, str]:
    try:
        with open(settings.ASSETS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        logger.error("Файл %s не найден", settings.ASSETS_FILE)
        return {}


def load_portfolio() -> dict:
    try:
        with open(settings.PORTFOLIO_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        logger.error("Файл %s не найден", settings.PORTFOLIO_FILE)
        return {}


def fetch_market_data(asset_ids: List[str]) -> Optional[Dict]:
    params = {
        "vs_currency": "usd",
        "ids": ",".join(asset_ids),
        "price_change_percentage": "7d,30d",
    }
    try:
        r = requests.get(settings.COINGECKO_MARKETS_URL, params=params, timeout=15)
        r.raise_for_status()
        return {a["id"]: a for a in r.json()}
    except Exception as e:
        logger.error("CoinGecko: %s", e)
        return None


def calculate_rsi(prices: List[float], period: int = 14) -> Optional[float]:
    if len(prices) < period + 1:
        return None
    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    gains = [d if d > 0 else 0 for d in deltas]
    losses = [-d if d < 0 else 0 for d in deltas]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    return 100 - (100 / (1 + (avg_gain / avg_loss)))


def fetch_rsi(ticker: str, interval: str) -> Optional[float]:
    params = {"symbol": f"{ticker.upper()}USDT", "interval": interval, "limit": 100}
    try:
        r = requests.get(settings.BINANCE_KLINES_URL, params=params, timeout=10)
        r.raise_for_status()
        return calculate_rsi([float(c[4]) for c in r.json()])
    except Exception as e:
        logger.warning("RSI %s/%s: %s", ticker, interval, e)
        return None


def fetch_all_rsis(ticker: str) -> Tuple[Optional[float], ...]:
    out = []
    for interval in ["4h", "1d", "1w", "1M"]:
        out.append(fetch_rsi(ticker, interval))
        time.sleep(0.2)
    return tuple(out)


def fetch_funding_rate(ticker: str) -> Optional[float]:
    params = {"symbol": f"{ticker.upper()}USDT"}
    try:
        r = requests.get(settings.BINANCE_FUNDING_URL, params=params, timeout=10)
        r.raise_for_status()
        return float(r.json().get("lastFundingRate", 0)) * 100
    except Exception as e:
        logger.warning("Funding %s: %s", ticker, e)
        return None


def fetch_open_interest(ticker: str) -> dict:
    params = {"symbol": f"{ticker.upper()}USDT", "period": "1d", "limit": 2}
    try:
        r = requests.get(settings.BINANCE_OI_URL, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        if len(data) < 2:
            return {"value": 0.0, "chg_24h": 0.0}
        cur = float(data[-1]["sumOpenInterestValue"])
        prev = float(data[-2]["sumOpenInterestValue"])
        return {"value": cur, "chg_24h": ((cur - prev) / prev * 100) if prev else 0.0}
    except Exception as e:
        logger.warning("OI %s: %s", ticker, e)
        return {"value": 0.0, "chg_24h": 0.0}


def get_full_market_snapshot() -> dict:
    assets = load_assets_config()
    if not assets:
        return {}
    market_data = fetch_market_data(list(assets.values()))
    if not market_data:
        return {}

    snapshot: dict = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "assets": {},
        "macro": {},
        "dominance": {},
        "calendar": [],
        "fear_and_greed": {},
        "derivatives": {},
        "portfolio": {
            "total_invested": 0.0, "total_current_value": 0.0,
            "cash": 0.0, "details": {},
        },
    }

    for ticker, asset_id in assets.items():
        if asset_id not in market_data:
            continue
        data = market_data[asset_id]
        rsi_4h, rsi_1d, rsi_1w, rsi_1m = fetch_all_rsis(ticker)
        oi = fetch_open_interest(ticker)
        funding = fetch_funding_rate(ticker)
        weighted = (funding / 100) * oi["value"] if funding is not None and oi["value"] else 0.0
        snapshot["assets"][ticker] = {
            "price": data.get("current_price", 0),
            "chg_24h": data.get("price_change_percentage_24h") or 0,
            "chg_7d": data.get("price_change_percentage_7d_in_currency") or 0,
            "chg_30d": data.get("price_change_percentage_30d_in_currency") or 0,
            "rsi_4h": rsi_4h, "rsi_1d": rsi_1d, "rsi_1w": rsi_1w, "rsi_1m": rsi_1m,
            "funding": funding, "oi_value": oi["value"], "oi_chg_24h": oi["chg_24h"],
            "weighted_funding": weighted,
        }

    snapshot["macro"] = fetch_macro_assets()
    snapshot["dominance"] = fetch_crypto_dominance()
    snapshot["calendar"] = fetch_economic_calendar()
    snapshot["fear_and_greed"] = fetch_fear_and_greed()

    # Деривативы (CVD, OI, funding) — best effort
    try:
        from core.derivatives import get_derivatives_snapshot
        for ticker in assets.keys():
            try:
                snapshot["derivatives"][ticker] = get_derivatives_snapshot(ticker)
            except Exception as e:
                logger.warning("Derivatives %s: %s", ticker, e)
    except Exception as e:
        logger.error("Derivatives module: %s", e)

    # Портфель
    portfolio = load_portfolio()
    if not portfolio:
        return snapshot
    cash = float(portfolio.get("USDT", 0))
    snapshot["portfolio"]["cash"] = cash
    total_invested = 0.0
    total_current = 0.0
    for ticker, info in portfolio.items():
        if ticker in ("USDT", "initial_capital", "journal") or ticker not in snapshot["assets"]:
            continue
        price = snapshot["assets"][ticker]["price"]
        amount = float(info.get("amount", 0))
        avg = float(info.get("avg_price", 0))
        cur_val = amount * price
        cost_val = amount * avg
        pnl = cur_val - cost_val
        total_invested += cost_val
        total_current += cur_val
        snapshot["portfolio"]["details"][ticker] = {
            "amount": amount, "avg_price": avg, "current_val": cur_val,
            "pnl": pnl, "pnl_pct": (pnl / cost_val * 100) if cost_val > 0 else 0.0,
        }
    snapshot["portfolio"]["total_invested"] = total_invested
    snapshot["portfolio"]["total_current_value"] = total_current
    journal = portfolio.get("journal", [])
    snapshot["portfolio"]["journal"] = journal
    journal_pnl = sum(i.get("amount_usd", 0.0) for i in journal
                      if i.get("type") in ("realized_loss", "realized_profit"))
    initial_capital = float(portfolio.get("initial_capital", total_invested + cash))
    total_balance = total_current + cash
    total_pnl = total_balance - initial_capital
    snapshot["portfolio"]["initial_capital"] = initial_capital
    snapshot["portfolio"]["unrealized_pnl"] = total_current - total_invested
    snapshot["portfolio"]["realized_pnl"] = journal_pnl if journal else (total_invested + cash) - initial_capital
    snapshot["portfolio"]["total_balance"] = total_balance
    snapshot["portfolio"]["total_pnl"] = total_pnl
    snapshot["portfolio"]["total_pnl_pct"] = (total_pnl / initial_capital * 100) if initial_capital > 0 else 0.0
    return snapshot