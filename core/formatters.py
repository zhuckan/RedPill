"""Форматирование сообщений для Telegram. Эмодзи разрешены только здесь."""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def _esc(v: Any) -> str:
    """HTML-экранирование."""
    if v is None:
        return "—"
    s = str(v)
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _short(text: str, max_len: int = 1200) -> str:
    if not text:
        return "—"
    text = text.strip()
    if len(text) <= max_len:
        return _esc(text)
    return _esc(text[:max_len].rstrip()) + "…"


# ============================================================
# Блок 1: Портфель (кнопка "Портфель")
# ============================================================

def build_market_message(snapshot: Dict[str, Any]) -> str:
    """Полный отчёт по рынку + портфелю (для кнопки «Портфель»)."""
    if not snapshot:
        return "❌ Нет данных."

    lines = [f"📊 <b>РЫНОК</b> · {_esc(snapshot.get('timestamp'))}", ""]

    # Активы
    for ticker, d in snapshot.get("assets", {}).items():
        price = d.get("price", 0)
        chg = d.get("chg_24h", 0)
        arrow = "🟢" if chg >= 0 else "🔴"
        lines.append(f"{arrow} <b>{ticker}</b>: ${price:,.2f} ({chg:+.2f}%)")
        lines.append(
            f"  RSI: 4h={_fmt(d.get('rsi_4h'))} 1d={_fmt(d.get('rsi_1d'))} "
            f"1w={_fmt(d.get('rsi_1w'))} 1M={_fmt(d.get('rsi_1m'))}"
        )
    lines.append("")

    # Портфель
    p = snapshot.get("portfolio", {})
    if p.get("details"):
        lines.append("💼 <b>ПОРТФЕЛЬ</b>")
        for ticker, d in p["details"].items():
            pnl = d.get("pnl", 0)
            pnl_pct = d.get("pnl_pct", 0)
            arrow = "🟢" if pnl >= 0 else "🔴"
            lines.append(
                f"{arrow} <b>{ticker}</b>: {d.get('amount', 0):.2f} шт | "
                f"ср. ${d.get('avg_price', 0):,.2f} | "
                f"сейчас ${d.get('current_val', 0):,.2f} | "
                f"PnL ${pnl:,.2f} ({pnl_pct:+.2f}%)"
            )
        lines.append("")
        lines.append(f"💰 Кэш: ${p.get('cash', 0):,.2f}")
        lines.append(f"📈 Баланс: ${p.get('total_balance', 0):,.2f}")
        lines.append(f"💵 Итого PnL: ${p.get('total_pnl', 0):,.2f} ({p.get('total_pnl_pct', 0):+.2f}%)")

    return "\n".join(lines)


# ============================================================
# Блок 2: Текст для LLM
# ============================================================

def build_market_text_for_ai(snapshot: Dict[str, Any]) -> str:
    """Сериализация снимка в текст для промпта агента."""
    if not snapshot:
        return "Нет данных."

    lines = [f"Timestamp: {snapshot.get('timestamp')}", ""]

    # Активы
    for ticker, d in snapshot.get("assets", {}).items():
        lines.append(
            f"{ticker}: ${d.get('price', 0):,.2f} | "
            f"24h={d.get('chg_24h', 0):+.2f}% | 7d={d.get('chg_7d', 0):+.2f}% | "
            f"30d={d.get('chg_30d', 0):+.2f}%"
        )
        lines.append(
            f"  RSI 4h={_fmt(d.get('rsi_4h'))} 1d={_fmt(d.get('rsi_1d'))} "
            f"1w={_fmt(d.get('rsi_1w'))} 1M={_fmt(d.get('rsi_1m'))}"
        )
        lines.append(
            f"  Funding={_fmt(d.get('funding'))}% | OI=${d.get('oi_value', 0):,.0f} "
            f"({d.get('oi_chg_24h', 0):+.2f}%)"
        )

    # Техника с мульти-TF
    try:
        from core.candles import get_all_candles
        from core.indicators import build_market_technical_block
        for ticker in snapshot.get("assets", {}).keys():
            candles = get_all_candles(ticker)
            lines.append("")
            lines.append(build_market_technical_block(ticker, candles))
    except Exception as e:
        lines.append(f"[Техника недоступна: {e}]")

    # Деривативы
    try:
        from core.derivatives import format_derivatives_block
        deriv = snapshot.get("derivatives", {})
        if deriv:
            lines.append("")
            lines.append(format_derivatives_block(deriv))
    except Exception as e:
        lines.append(f"[Деривативы недоступны: {e}]")

    # Макро
    if snapshot.get("macro"):
        lines.append("")
        lines.append("=== МАКРО ===")
        for k, v in snapshot["macro"].items():
            lines.append(f"{k}: ${v['price']:,.2f} ({v['chg_24h']:+.2f}%)")

    if snapshot.get("dominance"):
        lines.append("")
        dom = snapshot["dominance"]
        lines.append(f"Dominance: BTC={dom.get('BTC.D')}% USDT={dom.get('USDT.D')}%")

    if snapshot.get("fear_and_greed"):
        fg = snapshot["fear_and_greed"]
        lines.append(f"Fear&Greed: {fg.get('value')} ({fg.get('classification')})")

    if snapshot.get("calendar"):
        lines.append("")
        lines.append("=== КАЛЕНДАРЬ (High Impact) ===")
        for ev in snapshot["calendar"]:
            lines.append(f"{ev.get('date')} · {ev.get('country')} · {ev.get('title')}")

    # Портфель
    p = snapshot.get("portfolio", {})
    if p.get("details"):
        lines.append("")
        lines.append("=== ПОРТФЕЛЬ ===")
        for t, d in p["details"].items():
            lines.append(
                f"{t}: {d['amount']:.2f} шт, ср.${d['avg_price']:,.2f}, "
                f"тек.${d['current_val']:,.2f}, PnL={d['pnl_pct']:+.2f}%"
            )
        lines.append(
            f"Кэш: ${p.get('cash', 0):,.2f} | Баланс: ${p.get('total_balance', 0):,.2f} | "
            f"PnL: {p.get('total_pnl_pct', 0):+.2f}%"
        )

    return "\n".join(lines)


# ============================================================
# Блок 3: Главное сообщение — вердикт + шаги
# ============================================================

_DIR_MAP = {
    "long": ("🟢", "LONG"),
    "short": ("🔴", "SHORT"),
    "wait": ("⏸", "WAIT"),
}


def build_ai_main_message(result: Dict[str, Any]) -> str:
    """Главное сообщение: вердикт + план + 5 шагов рассуждения."""
    trading = result.get("trading") or {}
    original = (result.get("_original_draft") or {}).get("trading") or {}
    direction = (trading.get("direction") or "wait").lower()
    icon, label = _DIR_MAP.get(direction, ("⏸", "WAIT"))
    confidence = result.get("confidence", 0)
    regime = result.get("market_regime", "—")

    lines: List[str] = []
    lines.append(f"{icon} <b>ВЕРДИКТ: {label} BTC</b>")
    lines.append(f"🎯 Уверенность: <b>{confidence}%</b> · Режим: <b>{_esc(regime)}</b>")
    lines.append("")

    # ── План ──
    lines.append("💰 <b>ПЛАН</b>")
    if direction == "wait":
        orig_dir = (original.get("direction") or "").lower()
        if orig_dir in ("long", "short"):
            o_icon, o_label = _DIR_MAP[orig_dir]
            lines.append(f"⏸ <b>Переведено в режим ожидания</b> (изначально: {o_icon} {o_label})")
            if original.get("entry"):
                lines.append(f"📥 Изначальный вход: {_esc(original.get('entry'))}")
            if original.get("stop_loss"):
                lines.append(f"🛑 Изначальный стоп: {_esc(original.get('stop_loss'))}")
            if original.get("take_profit"):
                tps = " · ".join(_esc(x) for x in original.get("take_profit", []))
                lines.append(f"🎯 Изначальные TP: {tps}")
        rec_entry = trading.get("_recommended_entry")
        if rec_entry:
            lines.append(f"✅ Рекомендуемый вход для R:R ≥ 2.0: <b>${rec_entry:,.0f}</b>")
        if trading.get("stop_loss"):
            lines.append(f"🛑 Стоп для активации: {_esc(trading.get('stop_loss'))}")
        if trading.get("take_profit"):
            tps = " · ".join(_esc(x) for x in trading.get("take_profit", []))
            lines.append(f"🎯 Цель: {tps}")
    else:
        if trading.get("entry"):
            lines.append(f"📥 Вход: <b>{_esc(trading.get('entry'))}</b>")
        if trading.get("stop_loss"):
            lines.append(f"🛑 Стоп: <b>{_esc(trading.get('stop_loss'))}</b>")
        tps = trading.get("take_profit") or []
        if tps:
            lines.append(f"🎯 TP1: <b>{_esc(tps[0])}</b>" + (f" · TP2: {_esc(tps[1])}" if len(tps) > 1 else ""))
        if trading.get("risk_reward"):
            lines.append(f"⚖️ R:R = <b>{trading.get('risk_reward')}</b>")

    if trading.get("reasoning"):
        lines.append("")
        lines.append(f"📝 <i>{_short(trading.get('reasoning'), 600)}</i>")

    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")

    # ── 5 шагов рассуждения ──
    lines.append("🧠 <b>КАК Я ПРИШЁЛ К ВЫВОДУ</b>")
    lines.append("")
    lines.append("🔍 <b>1. Контекст (новости / макро)</b>")
    lines.append(_short(result.get("context_report", ""), 1500))
    lines.append("")
    lines.append("📊 <b>2. Позиция (техника / портфель)</b>")
    lines.append(_short(result.get("position_report", ""), 1500))
    lines.append("")
    lines.append("🐂 <b>3. Аргументы ЗА рост</b>")
    lines.append(_short(result.get("bull_report", ""), 1200))
    lines.append("")
    lines.append("🐻 <b>4. Аргументы ЗА падение</b>")
    lines.append(_short(result.get("bear_report", ""), 1200))

    # Сценарии — в главное сообщение (кратко)
    scenarios = result.get("scenarios") or {}
    if any(scenarios.get(k) for k in ("base_case", "bull_case", "bear_case")):
        lines.append("")
        lines.append("📈 <b>СЦЕНАРИИ</b>")
        for key, emoji in (("bull_case", "🟢"), ("base_case", "🟡"), ("bear_case", "🔴")):
            sc = scenarios.get(key) or {}
            if not sc:
                continue
            prob = sc.get("probability", 0)
            price = sc.get("price", "—")
            desc = sc.get("description", "")
            lines.append(f"{emoji} <b>{prob}%</b> — {_esc(price)}")
            if desc:
                lines.append(f"   <i>{_short(desc, 250)}</i>")

    return "\n".join(lines)


# ============================================================
# Блок 4: Детали — глубокое обоснование, портфель, триггеры
# ============================================================

def build_ai_details_message(result: Dict[str, Any]) -> str:
    """Детальное сообщение: развернутое обоснование, портфель, аналогії, триггеры."""
    lines: List[str] = []

    reasoning = result.get("reasoning", "")
    if reasoning:
        lines.append("━━━━━━━━━━━━━━━━━━━━")
        lines.append("🔎 <b>ГЛУБОКОЕ ОБОСНОВАНИЕ</b>")
        lines.append("")
        lines.append(_short(reasoning, 2500))
        lines.append("")

    # Портфель
    advice = result.get("portfolio_advice") or {}
    if advice:
        lines.append("━━━━━━━━━━━━━━━━━━━━")
        lines.append("💼 <b>ПОРТФЕЛЬ — РЕКОМЕНДАЦИИ</b>")
        action_icons = {"hold": "✋", "average_down": "📉", "sell": "🔴", "wait": "⏸", "split": "🔀", "deploy": "🚀"}
        for ticker, item in advice.items():
            if not isinstance(item, dict):
                continue
            action = item.get("action", "—")
            icon = action_icons.get(action, "•")
            reason = item.get("reason", "")
            lines.append(f"{icon} <b>{ticker}</b>: {_esc(action)}")
            if reason:
                lines.append(f"   <i>{_short(reason, 300)}</i>")
        lines.append("")

    # Исторические аналогии
    analogs = result.get("historical_analogies") or []
    if analogs:
        lines.append("━━━━━━━━━━━━━━━━━━━━")
        lines.append("📚 <b>ИСТОРИЧЕСКИЕ АНАЛОГИИ</b>")
        lines.append("")
        for a in analogs[:3]:
            if not isinstance(a, dict):
                continue
            event = a.get("event", "—")
            sim = a.get("similarity", "")
            diff = a.get("difference", "")
            pattern = a.get("pattern", "")
            lines.append(f"📖 <b>{_esc(event)}</b>")
            if sim: lines.append(f"   ✅ Похоже: {_short(sim, 200)}")
            if diff: lines.append(f"   ❌ Отличается: {_short(diff, 200)}")
            if pattern: lines.append(f"   🔁 Паттерн: {_short(pattern, 200)}")
            lines.append("")

    # Триггеры
    triggers = result.get("triggers_to_watch") or []
    if triggers:
        lines.append("━━━━━━━━━━━━━━━━━━━━")
        lines.append("⚡️ <b>ТРИГГЕРЫ ДЛЯ НАБЛЮДЕНИЯ</b>")
        for t in triggers:
            lines.append(f"• {_short(t, 250)}")
        lines.append("")

    # Инвалидация
    invalidation = result.get("invalidation_factors") or []
    if invalidation:
        lines.append("━━━━━━━━━━━━━━━━━━━━")
        lines.append("⚠️ <b>ЧТО СЛОМАЕТ ПРОГНОЗ</b>")
        for inv in invalidation:
            lines.append(f"• {_short(inv, 250)}")

    return "\n".join(lines)


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    try:
        return f"{float(v):.1f}"
    except (ValueError, TypeError):
        return str(v)