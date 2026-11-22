import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple, TypedDict

from exa_py import Exa
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langfuse import Langfuse, observe
from langfuse.langchain import CallbackHandler
from langgraph.graph import END, StateGraph

from config import settings
from core.news_parser import get_relevant_news_for_ai
from core.rag_memory import (
    find_knowledge,
    find_similar_situations,
    get_all_events_digest,
    get_portfolio_history,
    search_past_chat,
)

logger = logging.getLogger(__name__)

# --- Инициализация Langfuse и Exa ---
langfuse = Langfuse(
    public_key=settings.LANGFUSE_PUBLIC_KEY,
    secret_key=settings.LANGFUSE_SECRET_KEY,
    host=settings.LANGFUSE_HOST,
)
langfuse_handler = CallbackHandler()
exa_client = Exa(api_key=settings.EXA_API_KEY)

# --- R:R-дисциплина (Python Guard) ---
RR_THRESHOLD = 2.0
WIDTH_MAX_PCT = 2.0
WIDTH_TARGET_PCT = 0.8
RISK_MIN_PCT = 1.0
RISK_MAX_PCT = 3.5
ENTRY_NEAR_CURRENT_PCT = 2.0

# --- Инициализация LLM ---
# Для аналитиков используем быструю модель, для Судьи — основную.
analysis_llm = ChatGoogleGenerativeAI(
    model=settings.GEMINI_PRIMARY_MODEL,
    temperature=0.3,
    api_key=settings.GEMINI_API_KEY,
    timeout=180,
).with_fallbacks([
    ChatGoogleGenerativeAI(model=settings.GEMINI_FALLBACK_MODEL, api_key=settings.GEMINI_API_KEY, timeout=180)
])

judge_llm = ChatGoogleGenerativeAI(
    model=settings.GEMINI_PRIMARY_MODEL,
    temperature=0.1,
    api_key=settings.GEMINI_API_KEY,
    timeout=180,
)

# --- ПРОМПТЫ ДЛЯ АГЕНТОВ-СПЕЦИАЛИСТОВ ---
NEWS_PROMPT = "Ты — аналитик новостей. Твоя задача — прочитать новости и выделить 3-5 главных фактов, влияющих на BTC. Определи сентимент (bullish/bearish/neutral). Напиши краткий отчет."
MACRO_PROMPT = "Ты — макро-аналитик. Оцени SPX, DXY, золото, нефть и Fear & Greed. Как макро-фон влияет на крипту? Напиши краткий отчет."
TECH_PROMPT = "Ты — технический аналитик. Оцени график, RSI, уровни поддержки/сопротивления. Дай краткий отчет о структуре рынка."
KNOWLEDGE_PROMPT = "Ты — ученик трейдера. Найди в предоставленной статье и исторических событиях аналогии. Что говорит учитель? Напиши краткий отчет."
PORTFOLIO_PROMPT = "Ты — портфельный менеджер. Оцени текущие позиции, PnL и журнал операций. Стоит ли усреднять? Держать? Продавать? Напиши краткий отчет."
HISTORY_PROMPT = "Ты — историк. Изучи прошлые прогнозы агента и историю диалога. Какие ошибки были допущены ранее? Напиши краткий отчет."

# --- ПРОМПТЫ ДЛЯ ДЕБАТОВ ---
BULL_PROMPT = """Ты — Агент-Бык. Твоя задача — найти ВСЕ аргументы ЗА РОСТ BTC на основе отчетов аналитиков. 
Игнорируй негатив, ищи скрытый позитив. Если данных для роста нет — напиши "Аргументов за рост нет"."""
BEAR_PROMPT = """Ты — Агент-Медведь. Твоя задача — найти ВСЕ аргументы ЗА ПАДЕНИЕ BTC на основе отчетов аналитиков.
Игнорируй позитив, ищи скрытые риски. Если данных для падения нет — напиши "Аргументов за падение нет"."""

# --- ПРОМПТЫ ДЛЯ СУДЬИ И СКЕПТИКА ---
JUDGE_PROMPT = """Ты — Edward "Teddy" Daniels, главный судья. Ты прочитал дебаты Быка и Медведя, а также отчет портфельного менеджера.
Твоя задача — вынести взвешенный вердикт и составить торговый план.
ПРАВИЛА:
1. R:R = Прибыль_до_TP1 / Риск. Всегда считаем по ХУДШЕЙ границе набора.
2. Для LONG: стоп ДОЛЖЕН быть НИЖЕ bear_case.price. Для SHORT: стоп ДОЛЖЕН быть ВЫШЕ bull_case.price.
3. Если R:R < 2.0 — ставь direction = "wait".
4. Ширина entry ≤ 1.5%. Не пиши размашистые диапазоны.
5. Дай четкие советы по портфелю (SOL, ADA, LINK).

ВЫВОД — строго JSON:
{
  "analysis_summary": "Краткое резюме дебатов (кто победил и почему).",
  "trading": {
    "asset": "BTC", "direction": "wait | long | short",
    "entry": "$74,500 – $74,800", "stop_loss": "$71,500",
    "take_profit": ["$82,000", "$86,000"], "risk_reward": 2.5, "reasoning": "..."
  },
  "portfolio": {
    "SOL": {"action": "hold", "reason": "..."}, "ADA": {"action": "hold", "reason": "..."},
    "LINK": {"action": "hold", "reason": "..."}, "cash": {"action": "hold", "reason": "..."}
  },
  "scenarios": {
    "base_case": {"probability": 60, "price": "$X", "description": "..."},
    "bull_case": {"probability": 25, "price": "$Y", "description": "..."},
    "bear_case": {"probability": 15, "price": "$Z", "description": "..."}
  },
  "historical_analogies": [{"event": "...", "similarity": "...", "difference": "...", "pattern": "..."}],
  "prediction_summary": "Одна строка для истории.",
  "confidence": 75,
  "market_regime": "risk-on | risk-off | sideways",
  "triggers_to_watch": ["..."], "invalidation_factors": ["..."],
  "reasoning": "Развернутое обоснование на 200-400 слов."
}"""

SKEPTIC_PROMPT = """Ты — Риск-менеджер (Скептик). Проверь план Судьи.
Найди слабые места: что если новости окажутся ложными? Что если стоп выбьет шумом?
Если план плохой — напиши в reasoning "ПЛАН ОТКЛОНЕН" и объясни почему. Если хороший — подтверди."""


# --- Вспомогательные функции (R:R Guard) ---
def calculate_kv_cache(seq_len: int, batch_size: int = 1) -> float:
    return round((2 * batch_size * seq_len * 32 * 32 * 128 * 2) / (1024 * 1024), 2)


def _extract_prices(text: Any) -> List[float]:
    if not text: return []
    s = str(text).replace("$", "").replace(",", "").replace(" ", "")
    return [float(m) for m in re.findall(r"\d+(?:\.\d+)?", s)] if re.findall(r"\d+(?:\.\d+)?", s) else []


def _extract_current_btc_price(market_snapshot: str) -> Optional[float]:
    m = re.search(r"BTC:\s*\$?([\d,]+(?:\.\d+)?)", market_snapshot or "")
    return float(m.group(1).replace(",", "")) if m else None


def _extract_scenario_price(scenarios: Dict[str, Any], key: str) -> Optional[float]:
    prices = _extract_prices((scenarios or {}).get(key, {}).get("price"))
    return prices[0] if prices else None


def _fmt_entry_range(lo: float, hi: float) -> str:
    return f"${lo:,.0f} – ${hi:,.0f}" if lo >= 1000 else f"${lo:,.2f} – ${hi:,.2f}"


def _narrow_entry(lo: float, hi: float, target: float) -> Tuple[float, float]:
    mid = (lo + hi) / 2
    half = mid * (target / 2) / 100
    return mid - half, mid + half


def _calc_rr_from_prices(entry: float, stop: float, tp1: float, direction: str) -> Optional[float]:
    risk = (entry - stop) if direction == "long" else (stop - entry)
    reward = (tp1 - entry) if direction == "long" else (entry - tp1)
    return round(reward / risk, 2) if risk > 0 and reward > 0 else None


def _calc_recommended_entry(stop: float, tp1: float, direction: str) -> Optional[float]:
    return round((tp1 + RR_THRESHOLD * stop) / (1 + RR_THRESHOLD), 2) if direction == "long" else round(
        (RR_THRESHOLD * stop + tp1) / (1 + RR_THRESHOLD), 2)


def _fix_risk_reward(result: Dict[str, Any], market_snapshot: str = "") -> Dict[str, Any]:
    trading = result.get("trading") or {}
    direction = (trading.get("direction") or "").lower()
    if direction not in ("long", "short"): return result

    entry_prices, stop_prices = _extract_prices(trading.get("entry")), _extract_prices(trading.get("stop_loss"))
    tp1_prices = _extract_prices((trading.get("take_profit") or [None])[0])
    if not entry_prices or not stop_prices or not tp1_prices: return result

    entry_min, entry_max = min(entry_prices), max(entry_prices)
    stop, tp1 = stop_prices[0], tp1_prices[0]
    current_price, scenarios = _extract_current_btc_price(market_snapshot), result.get("scenarios") or {}

    width_pct = ((entry_max - entry_min) / entry_max * 100) if entry_max > 0 else 0
    narrowed = False
    if width_pct > WIDTH_MAX_PCT:
        entry_min, entry_max = _narrow_entry(entry_min, entry_max, WIDTH_TARGET_PCT)
        trading["entry"] = _fmt_entry_range(entry_min, entry_max)
        narrowed = True

    worst_entry = entry_max if direction == "long" else entry_min
    risk_pct = (abs(worst_entry - stop) / worst_entry * 100) if worst_entry > 0 else 0
    calculated_rr = _calc_rr_from_prices(worst_entry, stop, tp1, direction) or 0.0

    scenario_warnings = []
    if direction == "long":
        bear_price = _extract_scenario_price(scenarios, "bear_case")
        if bear_price is not None and stop >= bear_price:
            scenario_warnings.append(
                f"⚠️ Стоп ${stop:,.0f} ≥ bear_case.price ${bear_price:,.0f}. Для long стоп должен быть НИЖЕ.")
    elif direction == "short":
        bull_price = _extract_scenario_price(scenarios, "bull_case")
        if bull_price is not None and stop <= bull_price:
            scenario_warnings.append(
                f"⚠️ Стоп ${stop:,.0f} ≤ bull_case.price ${bull_price:,.0f}. Для short стоп должен быть ВЫШЕ.")

    force_wait = calculated_rr < RR_THRESHOLD
    if not force_wait and current_price:
        lo, hi = current_price * (1 - ENTRY_NEAR_CURRENT_PCT / 100), current_price * (1 + ENTRY_NEAR_CURRENT_PCT / 100)
        if worst_entry < lo or worst_entry > hi:
            force_wait = True
            scenario_warnings.append(f"⚠️ Вход ${worst_entry:,.0f} вне ±2% от текущей цены (${current_price:,.0f}).")

    if force_wait:
        recommended_entry = _calc_recommended_entry(stop, tp1, direction)
        trading.update({"direction": "wait", "risk_reward": 0, "entry": None, "stop_loss": f"${stop:,.0f}",
                        "take_profit": [f"${tp1:,.0f}"]})
        if recommended_entry: trading["_recommended_entry"] = recommended_entry

        parts = [f"⚠️ R:R при худшем входе = {calculated_rr:.2f} (< {RR_THRESHOLD}). План переведён в режим ожидания."]
        if recommended_entry:
            cmp = "≤" if direction == "long" else "≥"
            parts.append(f"Для R:R ≥ {RR_THRESHOLD} нужен вход {cmp} ${recommended_entry:,.0f}.")
        parts.extend(scenario_warnings)
        parts.append(f"Изначальный план Судьи: {direction} при входе {trading.get('entry', '—')}.")
        trading["reasoning"] = " ".join(parts)
        result["trading"] = trading
    else:
        trading["risk_reward"] = calculated_rr
        if narrowed: scenario_warnings.append(f"ℹ️ Диапазон был сужен до {WIDTH_TARGET_PCT:.1f}%.")
        if risk_pct > RISK_MAX_PCT:
            scenario_warnings.append(f"⚠️ Стоп далеко ({risk_pct:.1f}% > {RISK_MAX_PCT:.1f}%).")
        elif risk_pct < RISK_MIN_PCT:
            scenario_warnings.append(f"⚠️ Стоп близко ({risk_pct:.1f}% < {RISK_MIN_PCT:.1f}%).")
        if scenario_warnings:
            trading["reasoning"] = "\n\n".join([" ".join(scenario_warnings), trading.get("reasoning", "")])
        result["trading"] = trading
    return result


# --- Граф и Состояние ---
class AgentState(TypedDict):
    market_snapshot: str
    portfolio: Dict[str, Any]
    image_b64: str
    user_comment: str
    past_context: List[Dict[str, Any]]
    knowledge_context: List[Dict[str, Any]]
    events_digest: str
    news_context: str
    web_context: str
    portfolio_history: List[Dict[str, Any]]
    chat_history: List[Dict[str, str]]
    past_chat_context: List[Dict[str, str]]
    journal: List[Dict[str, Any]]

    # Отчеты агентов
    news_report: str
    macro_report: str
    tech_report: str
    knowledge_report: str
    portfolio_report: str
    history_report: str
    bull_report: str
    bear_report: str

    # Финальный результат
    draft: Dict[str, Any]
    trading: Dict[str, Any]
    portfolio_advice: Dict[str, Any]
    prediction_summary: str
    confidence: int
    market_regime: str
    scenarios: Dict[str, Any]
    triggers_to_watch: List[str]
    invalidation_factors: List[str]
    reasoning: str
    chart_reading: str
    analysis_steps: List[str]
    historical_analogies: List[Dict[str, str]]
    error: str
    kv_cache_mb: float
    token_length: int


def _extract_text(content: Any) -> str:
    return "".join(b if isinstance(b, str) else b.get("text", "") for b in content) if isinstance(content,
                                                                                                  list) else str(
        content)


def _parse_json(raw: str) -> Dict[str, Any]:
    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0]
    elif "```" in raw:
        raw = raw.split("```")[1].split("```")[0]
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match: raise ValueError("JSON не найден")
    return json.loads(match.group(0))


# --- УЗЛЫ ГРАФА ---
def gather_context_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Gather: Сбор контекста")
    return {
        "past_context": find_similar_situations(state["market_snapshot"], limit=3),
        "knowledge_context": find_knowledge("макро сценарий, зоны покупки, DCA", limit=5),
        "events_digest": get_all_events_digest(),
        "news_context": get_relevant_news_for_ai(state["market_snapshot"][:500]),
        "portfolio_history": get_portfolio_history(limit=5),
        "past_chat_context": search_past_chat(state.get("user_comment") or "анализ рынка", limit=5),
        "web_context": "Веб-поиск не требуется (используем Exa при необходимости)."
    }


def news_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Новости")
    prompt = f"{NEWS_PROMPT}\n\nНовости: {state['news_context']}\nВеб: {state['web_context']}"
    return {"news_report": _extract_text(analysis_llm.invoke([HumanMessage(content=prompt)]).content)}


def macro_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Макро")
    prompt = f"{MACRO_PROMPT}\n\nДанные: {state['market_snapshot']}"
    return {"macro_report": _extract_text(analysis_llm.invoke([HumanMessage(content=prompt)]).content)}


def tech_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Техника")
    prompt = f"{TECH_PROMPT}\n\nДанные: {state['market_snapshot']}"
    if state.get("image_b64"):
        msg = HumanMessage(content=[{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{state['image_b64']}"}}])
    else:
        msg = HumanMessage(content=prompt)
    return {"tech_report": _extract_text(analysis_llm.invoke([msg]).content)}


def knowledge_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: База знаний")
    prompt = f"{KNOWLEDGE_PROMPT}\n\nСтатья: {state['knowledge_context']}\nИстория: {state['events_digest']}"
    return {"knowledge_report": _extract_text(analysis_llm.invoke([HumanMessage(content=prompt)]).content)}


def portfolio_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Портфель")
    prompt = f"{PORTFOLIO_PROMPT}\n\nПортфель: {json.dumps(state['portfolio'], ensure_ascii=False)}\nЖурнал: {state['journal']}"
    return {"portfolio_report": _extract_text(analysis_llm.invoke([HumanMessage(content=prompt)]).content)}


def history_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: История")
    prompt = f"{HISTORY_PROMPT}\n\nПрошлые прогнозы: {json.dumps(state['past_context'], ensure_ascii=False)}\nДиалог: {state['chat_history']}"
    return {"history_report": _extract_text(analysis_llm.invoke([HumanMessage(content=prompt)]).content)}


def bull_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Бык")
    reports = f"Новости: {state['news_report']}\nМакро: {state['macro_report']}\nТехника: {state['tech_report']}\nЗнания: {state['knowledge_report']}\nПортфель: {state['portfolio_report']}\nИстория: {state['history_report']}"
    prompt = f"{BULL_PROMPT}\n\nОтчеты аналитиков:\n{reports}"
    return {"bull_report": _extract_text(analysis_llm.invoke([HumanMessage(content=prompt)]).content)}


def bear_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Медведь")
    reports = f"Новости: {state['news_report']}\nМакро: {state['macro_report']}\nТехника: {state['tech_report']}\nЗнания: {state['knowledge_report']}\nПортфель: {state['portfolio_report']}\nИстория: {state['history_report']}"
    prompt = f"{BEAR_PROMPT}\n\nОтчеты аналитиков:\n{reports}"
    return {"bear_report": _extract_text(analysis_llm.invoke([HumanMessage(content=prompt)]).content)}


def judge_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Судья (Teddy)")
    prompt = f"{JUDGE_PROMPT}\n\nДебаты Быка:\n{state['bull_report']}\n\nДебаты Медведя:\n{state['bear_report']}\n\nПортфель: {state['portfolio_report']}"
    try:
        res = _extract_text(judge_llm.invoke([HumanMessage(content=prompt)]).content)
        draft = _parse_json(res)
        return {"draft": draft, "error": ""}
    except Exception as e:
        logger.error(f"Ошибка Судьи: {e}")
        return {"draft": {}, "error": str(e)}


def risk_manager_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Скептик (Риск-менеджер)")
    draft = state["draft"]
    if not draft: return {"error": "Нет черновика от Судьи"}

    # 1. Скептик (LLM) оценивает
    prompt = f"{SKEPTIC_PROMPT}\n\nПлан Судьи:\n{json.dumps(draft.get('trading', {}), ensure_ascii=False)}\n\nОбоснование: {draft.get('reasoning', '')}"
    skeptic_review = _extract_text(analysis_llm.invoke([HumanMessage(content=prompt)]).content)

    # 2. Python Guard применяет математику
    result = _fix_risk_reward(draft, market_snapshot=state.get("market_snapshot", ""))

    # Добавляем комментарий скептика в обоснование
    old_reasoning = result.get("trading", {}).get("reasoning", "")
    result.setdefault("trading", {})["reasoning"] = f"{old_reasoning}\n\n🛡️ Скептик: {skeptic_review}"

    seq_len = len(json.dumps(result)) + len(skeptic_review)
    return {
        "trading": result.get("trading", {}),
        "portfolio_advice": result.get("portfolio", {}),
        "prediction_summary": result.get("prediction_summary", ""),
        "confidence": int(result.get("confidence", 0) or 0),
        "market_regime": result.get("market_regime", ""),
        "scenarios": result.get("scenarios", {}),
        "triggers_to_watch": result.get("triggers_to_watch", []),
        "invalidation_factors": result.get("invalidation_factors", []),
        "reasoning": result.get("reasoning", ""),
        "chart_reading": result.get("chart_reading", ""),
        "analysis_steps": result.get("analysis_steps", []),
        "historical_analogies": result.get("historical_analogies", []),
        "kv_cache_mb": calculate_kv_cache(seq_len),
        "token_length": seq_len,
        "error": ""
    }


# --- СБОРКА ГРАФА ---
workflow = StateGraph(AgentState)

workflow.add_node("gather", gather_context_node)
workflow.add_node("news_agent", news_agent_node)
workflow.add_node("macro_agent", macro_agent_node)
workflow.add_node("tech_agent", tech_agent_node)
workflow.add_node("knowledge_agent", knowledge_agent_node)
workflow.add_node("portfolio_agent", portfolio_agent_node)
workflow.add_node("history_agent", history_agent_node)
workflow.add_node("bull_agent", bull_agent_node)
workflow.add_node("bear_agent", bear_agent_node)
workflow.add_node("judge", judge_node)
workflow.add_node("risk_manager", risk_manager_node)

workflow.set_entry_point("gather")

# Параллельный запуск 6 аналитиков
workflow.add_edge("gather", "news_agent")
workflow.add_edge("gather", "macro_agent")
workflow.add_edge("gather", "tech_agent")
workflow.add_edge("gather", "knowledge_agent")
workflow.add_edge("gather", "portfolio_agent")
workflow.add_edge("gather", "history_agent")

# Все 6 аналитиков передают данные Быку и Медведю
for agent in ["news_agent", "macro_agent", "tech_agent", "knowledge_agent", "portfolio_agent", "history_agent"]:
    workflow.add_edge(agent, "bull_agent")
    workflow.add_edge(agent, "bear_agent")

# Бык и Медведь передают слово Судье
workflow.add_edge("bull_agent", "judge")
workflow.add_edge("bear_agent", "judge")

# Судья передает план Скептику
workflow.add_edge("judge", "risk_manager")
workflow.add_edge("risk_manager", END)

agent_app = workflow.compile()


@observe(name="crypto_agent_run")
def generate_ai_prediction(
        market_snapshot: str, portfolio: Dict[str, Any], image_b64: str = "",
        user_comment: str = "", session_id: str = "default_session",
        chat_history: List[Dict[str, str]] | None = None,
) -> Dict[str, Any]:
    config = {"callbacks": [langfuse_handler], "metadata": {"langfuse_session_id": session_id}}
    journal = portfolio.get("journal", []) if isinstance(portfolio, dict) else []

    result = agent_app.invoke({
        "market_snapshot": market_snapshot, "portfolio": portfolio, "image_b64": image_b64,
        "user_comment": user_comment, "chat_history": chat_history or [], "journal": journal,
    }, config=config)

    try:
        trace_id = langfuse.get_current_trace_id()
    except Exception:
        trace_id = None

    if result.get("kv_cache_mb") is not None:
        langfuse.update_current_span(
            metadata={"kv_cache_mb": result["kv_cache_mb"], "token_length": result["token_length"]})

    result["trace_id"] = trace_id
    return result