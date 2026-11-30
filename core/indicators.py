"""Технические индикаторы для анализа OHLCV.

Реализации без numpy/pandas — только stdlib. Быстро, без лишних зависимостей.
Все функции принимают списки Candle или list[float] и возвращают:
- число (последнее значение), или
- список значений, или
- None если данных недостаточно.

Индикаторы собраны по классическим формулам (Wilder, Bollinger, Appel).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from core.candles import Candle


# --- Базовые ---

def sma(values: List[float], period: int) -> Optional[float]:
    if len(values) < period:
        return None
    return sum(values[-period:]) / period


def ema(values: List[float], period: int) -> Optional[float]:
    if len(values) < period:
        return None
    k = 2 / (period + 1)
    ema_val = sum(values[:period]) / period
    for v in values[period:]:
        ema_val = v * k + ema_val * (1 - k)
    return ema_val


# --- RSI (Wilder) ---

def rsi(closes: List[float], period: int = 14) -> Optional[float]:
    if len(closes) < period + 1:
        return None
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [d if d > 0 else 0 for d in deltas]
    losses = [-d if d < 0 else 0 for d in deltas]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


# --- MACD ---

def macd(
    closes: List[float], fast: int = 12, slow: int = 26, signal: int = 9
) -> Optional[Dict[str, float]]:
    if len(closes) < slow + signal:
        return None
    # Считаем EMA-fast и EMA-slow последовательно
    def ema_series(values: List[float], p: int) -> List[float]:
        k = 2 / (p + 1)
        out = []
        prev = sum(values[:p]) / p
        out.append(prev)
        for v in values[p:]:
            prev = v * k + prev * (1 - k)
            out.append(prev)
        return out

    fast_ema = ema_series(closes, fast)
    slow_ema = ema_series(closes, slow)
    # Выравниваем по длине (fast длиннее slow)
    offset = len(fast_ema) - len(slow_ema)
    macd_line = [fast_ema[i + offset] - slow_ema[i] for i in range(len(slow_ema))]
    signal_line = ema_series(macd_line, signal)
    histogram = macd_line[-1] - signal_line[-1]
    return {
        "macd": round(macd_line[-1], 4),
        "signal": round(signal_line[-1], 4),
        "histogram": round(histogram, 4),
    }


# --- Bollinger Bands ---

def bollinger(
    closes: List[float], period: int = 20, num_std: float = 2.0
) -> Optional[Dict[str, float]]:
    if len(closes) < period:
        return None
    recent = closes[-period:]
    mean = sum(recent) / period
    variance = sum((x - mean) ** 2 for x in recent) / period
    std = math.sqrt(variance)
    upper = mean + num_std * std
    lower = mean - num_std * std
    width = (upper - lower) / mean * 100 if mean else 0
    percent_b = (closes[-1] - lower) / (upper - lower) * 100 if upper != lower else 50
    return {
        "upper": round(upper, 2),
        "middle": round(mean, 2),
        "lower": round(lower, 2),
        "width_pct": round(width, 2),
        "percent_b": round(percent_b, 2),
    }


# --- ATR (Wilder) ---

def atr(candles: List[Candle], period: int = 14) -> Optional[float]:
    if len(candles) < period + 1:
        return None
    trs = []
    for i in range(1, len(candles)):
        h, l, prev_c = candles[i].high, candles[i].low, candles[i - 1].close
        tr = max(h - l, abs(h - prev_c), abs(l - prev_c))
        trs.append(tr)
    if len(trs) < period:
        return None
    atr_val = sum(trs[:period]) / period
    for tr in trs[period:]:
        atr_val = (atr_val * (period - 1) + tr) / period
    return atr_val


# --- ADX (Wilder) ---

def adx(candles: List[Candle], period: int = 14) -> Optional[Dict[str, float]]:
    if len(candles) < period * 2 + 1:
        return None
    plus_dm, minus_dm, trs = [], [], []
    for i in range(1, len(candles)):
        up = candles[i].high - candles[i - 1].high
        down = candles[i - 1].low - candles[i].low
        plus_dm.append(up if up > down and up > 0 else 0)
        minus_dm.append(down if down > up and down > 0 else 0)
        h, l, prev_c = candles[i].high, candles[i].low, candles[i - 1].close
        trs.append(max(h - l, abs(h - prev_c), abs(l - prev_c)))

    def smooth_wilder(values, p):
        out = [sum(values[:p])]
        for v in values[p:]:
            out.append(out[-1] - out[-1] / p + v)
        return out

    tr_s = smooth_wilder(trs, period)
    plus_s = smooth_wilder(plus_dm, period)
    minus_s = smooth_wilder(minus_dm, period)
    plus_di = [100 * p / t if t else 0 for p, t in zip(plus_s, tr_s)]
    minus_di = [100 * m / t if t else 0 for m, t in zip(minus_s, tr_s)]
    dx = [100 * abs(p - m) / (p + m) if (p + m) else 0 for p, m in zip(plus_di, minus_di)]
    if len(dx) < period:
        return None
    adx_val = sum(dx[:period]) / period
    for v in dx[period:]:
        adx_val = (adx_val * (period - 1) + v) / period
    return {
        "adx": round(adx_val, 2),
        "plus_di": round(plus_di[-1], 2),
        "minus_di": round(minus_di[-1], 2),
    }


# --- Stochastic ---

def stochastic(
    candles: List[Candle], k_period: int = 14, d_period: int = 3
) -> Optional[Dict[str, float]]:
    if len(candles) < k_period + d_period:
        return None
    k_values = []
    for i in range(k_period - 1, len(candles)):
        window = candles[i - k_period + 1: i + 1]
        high = max(c.high for c in window)
        low = min(c.low for c in window)
        if high == low:
            k_values.append(50)
        else:
            k_values.append((candles[i].close - low) / (high - low) * 100)
    if len(k_values) < d_period:
        return None
    d_val = sum(k_values[-d_period:]) / d_period
    return {"k": round(k_values[-1], 2), "d": round(d_val, 2)}


# --- OBV ---

def obv(candles: List[Candle], ma_period: int = 20) -> Optional[Dict[str, float]]:
    if len(candles) < ma_period + 1:
        return None
    obv_series = [0.0]
    for i in range(1, len(candles)):
        if candles[i].close > candles[i - 1].close:
            obv_series.append(obv_series[-1] + candles[i].volume)
        elif candles[i].close < candles[i - 1].close:
            obv_series.append(obv_series[-1] - candles[i].volume)
        else:
            obv_series.append(obv_series[-1])
    recent_ma = sum(obv_series[-ma_period:]) / ma_period
    trend = "up" if obv_series[-1] > recent_ma else "down"
    return {"obv": round(obv_series[-1], 2), "obv_trend": trend}


# --- VWAP ---

def vwap(candles: List[Candle]) -> Optional[float]:
    if not candles:
        return None
    total_pv = sum(((c.high + c.low + c.close) / 3) * c.volume for c in candles)
    total_v = sum(c.volume for c in candles)
    return round(total_pv / total_v, 2) if total_v else None


# --- Volume Profile ---

def volume_profile(
    candles: List[Candle], bins: int = 20
) -> Optional[Dict[str, object]]:
    """Строит профиль объёма: POC (point of control) и value area 70%."""
    if len(candles) < bins:
        return None
    lows = [c.low for c in candles]
    highs = [c.high for c in candles]
    price_min, price_max = min(lows), max(highs)
    if price_max == price_min:
        return None
    step = (price_max - price_min) / bins
    buckets = [0.0] * bins
    for c in candles:
        mid = (c.high + c.low + c.close) / 3
        idx = min(int((mid - price_min) / step), bins - 1)
        buckets[idx] += c.volume
    poc_idx = buckets.index(max(buckets))
    poc_price = price_min + step * (poc_idx + 0.5)

    # Value area 70%
    total_vol = sum(buckets)
    target = total_vol * 0.7
    selected = {poc_idx}
    accumulated = buckets[poc_idx]
    left, right = poc_idx - 1, poc_idx + 1
    while accumulated < target and (left >= 0 or right < bins):
        if left >= 0 and (right >= bins or buckets[left] >= buckets[right]):
            selected.add(left)
            accumulated += buckets[left]
            left -= 1
        elif right < bins:
            selected.add(right)
            accumulated += buckets[right]
            right += 1
        else:
            break
    va_low = price_min + step * min(selected)
    va_high = price_min + step * (max(selected) + 1)
    return {
        "poc": round(poc_price, 2),
        "value_area_low": round(va_low, 2),
        "value_area_high": round(va_high, 2),
    }


# --- Fibonacci retracement ---

def fibonacci_levels(candles: List[Candle], lookback: int = 100) -> Optional[Dict[str, float]]:
    if len(candles) < lookback:
        return None
    window = candles[-lookback:]
    high = max(c.high for c in window)
    low = min(c.low for c in window)
    if high == low:
        return None
    diff = high - low
    return {
        "swing_high": round(high, 2),
        "swing_low": round(low, 2),
        "fib_236": round(high - diff * 0.236, 2),
        "fib_382": round(high - diff * 0.382, 2),
        "fib_500": round(high - diff * 0.500, 2),
        "fib_618": round(high - diff * 0.618, 2),
        "fib_786": round(high - diff * 0.786, 2),
    }


# --- Comprehensive snapshot ---

def compute_all_indicators(candles: List[Candle], timeframe: str) -> Dict[str, object]:
    """Возвращает все индикаторы для таймфрейма в одном словаре."""
    if not candles:
        return {"timeframe": timeframe, "error": "no data"}
    closes = [c.close for c in candles]
    return {
        "timeframe": timeframe,
        "last_price": candles[-1].close,
        "rsi": rsi(closes, 14),
        "ema20": ema(closes, 20),
        "ema50": ema(closes, 50),
        "ema200": ema(closes, 200),
        "macd": macd(closes),
        "bollinger": bollinger(closes),
        "atr": atr(candles, 14),
        "adx": adx(candles, 14),
        "stochastic": stochastic(candles),
        "obv": obv(candles),
        "vwap": vwap(candles),
        "volume_profile": volume_profile(candles),
        "fibonacci": fibonacci_levels(candles, 100),
    }


def build_market_technical_block(symbol: str, all_candles: Dict[str, List[Candle]]) -> str:
    """Сериализует индикаторы всех таймфреймов в читаемый блок для промпта."""
    lines = [f"=== ТЕХНИЧЕСКИЙ АНАЛИЗ {symbol} (мульти-TF) ==="]
    for tf, candles in all_candles.items():
        ind = compute_all_indicators(candles, tf)
        if ind.get("error"):
            lines.append(f"[{tf}] нет данных")
            continue
        lines.append(f"\n[{tf}] цена={ind['last_price']}")
        lines.append(
            f"  RSI={_fmt(ind['rsi'])}  EMA20={_fmt(ind['ema20'])}  "
            f"EMA50={_fmt(ind['ema50'])}  EMA200={_fmt(ind['ema200'])}"
        )
        if ind["macd"]:
            m = ind["macd"]
            lines.append(
                f"  MACD={m['macd']} signal={m['signal']} hist={m['histogram']}"
            )
        if ind["bollinger"]:
            b = ind["bollinger"]
            lines.append(
                f"  BB: [{b['lower']} — {b['middle']} — {b['upper']}] "
                f"width={b['width_pct']}% %B={b['percent_b']}"
            )
        lines.append(f"  ATR={_fmt(ind['atr'])}  VWAP={_fmt(ind['vwap'])}")
        if ind["adx"]:
            a = ind["adx"]
            lines.append(f"  ADX={a['adx']} (+DI={a['plus_di']} -DI={a['minus_di']})")
        if ind["stochastic"]:
            s = ind["stochastic"]
            lines.append(f"  Stoch K={s['k']} D={s['d']}")
        if ind["obv"]:
            o = ind["obv"]
            lines.append(f"  OBV-тренд: {o['obv_trend']}")
        if ind["volume_profile"]:
            vp = ind["volume_profile"]
            lines.append(
                f"  VolumeProfile: POC={vp['poc']} "
                f"VA=[{vp['value_area_low']} — {vp['value_area_high']}]"
            )
        if ind["fibonacci"]:
            f = ind["fibonacci"]
            lines.append(
                f"  Fibo от {f['swing_low']} до {f['swing_high']}: "
                f"0.382={f['fib_382']} 0.5={f['fib_500']} 0.618={f['fib_618']}"
            )
    return "\n".join(lines)


def _fmt(v: Optional[float]) -> str:
    if v is None:
        return "n/a"
    return f"{v:.2f}"