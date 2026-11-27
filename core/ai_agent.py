import json
import logging
import operator
import re
from typing import Annotated, Any, Dict, List, Optional, Tuple, TypedDict

from exa_py import Exa
from google.api_core.exceptions import ResourceExhausted, ServiceUnavailable
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleAPIError
from langfuse import Langfuse, observe
from langfuse.langchain import CallbackHandler
from langgraph.graph import END, StateGraph
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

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

# --- Langfuse / Exa ---
langfuse = Langfuse(
    public_key=settings.LANGFUSE_PUBLIC_KEY,
    secret_key=settings.LANGFUSE_SECRET_KEY,
    host=settings.LANGFUSE_HOST,
)
langfuse_handler = CallbackHandler()
exa_client = Exa(api_key=settings.EXA_API_KEY)

# --- R:R-дисциплина ---
RR_THRESHOLD = 2.0
WIDTH_MAX_PCT = 2.0
WIDTH_TARGET_PCT = 0.8
RISK_MIN_PCT = 1.0
RISK_MAX_PCT = 3.5
ENTRY_NEAR_CURRENT_PCT = 2.0

# --- Транзиентные исключения ---
_TRANSIENT_EXCEPTIONS: Tuple[type, ...] = (
    GoogleAPIError,
    ResourceExhausted,
    ServiceUnavailable,
)

try:
    from google.genai.errors import APIError as _GenAIAPIError  # type: ignore

    _TRANSIENT_EXCEPTIONS = _TRANSIENT_EXCEPTIONS + (_GenAIAPIError,)
except ImportError:
    pass

_TRANSIENT_EXCEPTION_NAMES = {
    "APIError",
    "ServerError",
    "ClientError",
    "ServiceUnavailable",
    "ResourceExhausted",
    "GoogleAPIError",
    "DeadlineExceeded",
    "TimeoutError",
    "ConnectionError",
    "ReadTimeout",
}


def _is_transient_error(exc: BaseException) -> bool:
    """Транзиентная ли ошибка (503/429/сеть/таймаут).

    Проверяет и по типу, и по имени класса. Второй способ нужен, потому что
    google-genai использует внутренний ServerError, не наследующийся от
    публичных классов LangChain.
    """
    if isinstance(exc, _TRANSIENT_EXCEPTIONS):
        return True
    return exc.__class__.__name__ in _TRANSIENT_EXCEPTION_NAMES


@retry(
    retry=retry_if_exception(_is_transient_error),
    wait=wait_exponential_jitter(
        initial=settings.LLM_RETRY_INITIAL_WAIT,
        max=settings.LLM_RETRY_MAX_WAIT,
    ),
    stop=stop_after_attempt(settings.LLM_PRIMARY_RETRY_ATTEMPTS),
    reraise=True,
)
def _invoke_primary_with_retry(
    llm: Runnable,
    messages: List[Any],
    config: Optional[RunnableConfig] = None,
) -> Any:
    return llm.invoke(messages, config=config)


@retry(
    retry=retry_if_exception(_is_transient_error),
    wait=wait_exponential_jitter(
        initial=settings.LLM_RETRY_INITIAL_WAIT,
        max=settings.LLM_RETRY_MAX_WAIT,
    ),
    stop=stop_after_attempt(settings.LLM_FALLBACK_RETRY_ATTEMPTS),
    reraise=True,
)
def _invoke_fallback_with_retry(
    llm: Runnable,
    messages: List[Any],
    config: Optional[RunnableConfig] = None,
) -> Any:
    return llm.invoke(messages, config=config)


def _build_gemini(model_name: str, temperature: float) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_name,
        api_key=settings.GEMINI_API_KEY,
        temperature=temperature,
        timeout=settings.LLM_TIMEOUT_SECONDS,
        max_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
    )


def _invoke_with_fallback(
    messages: List[Any],
    temperature: float,
    trace_label: str = "llm",
    config: Optional[RunnableConfig] = None,
) -> Tuple[str, str]:
    """Primary Gemini с retry → fallback Gemini с retry.

    Возвращает (текст, имя_модели_которая_ответила).
    Нетранзиентные ошибки primary (например, неверный промпт) пробрасываются
    сразу — fallback в этом случае не поможет.
    """
    primary = _build_gemini(settings.GEMINI_PRIMARY_MODEL, temperature)
    fallback = _build_gemini(settings.GEMINI_FALLBACK_MODEL, temperature)

    try:
        response = _invoke_primary_with_retry(primary, messages, config)
        logger.info(
            "%s: ответила primary-модель %s", trace_label, settings.GEMINI_PRIMARY_MODEL
        )
        return _extract_text(response.content), settings.GEMINI_PRIMARY_MODEL
    except Exception as primary_exc:
        if not _is_transient_error(primary_exc):
            logger.error(
                "%s: primary упала с НЕтранзиентной ошибкой (%s) — fallback бессмысленен",
                trace_label,
                primary_exc.__class__.__name__,
            )
            raise
        logger.warning(
            "%s: primary %s недоступна (%s) — сразу переключаюсь на fallback %s",
            trace_label,
            settings.GEMINI_PRIMARY_MODEL,
            primary_exc.__class__.__name__,
            settings.GEMINI_FALLBACK_MODEL,
        )

    try:
        response = _invoke_fallback_with_retry(fallback, messages, config)
        logger.info(
            "%s: ответила fallback-модель %s", trace_label, settings.GEMINI_FALLBACK_MODEL
        )
        return _extract_text(response.content), settings.GEMINI_FALLBACK_MODEL
    except Exception as fallback_exc:
        logger.error(
            "%s: fallback %s тоже упала после всех retry: %s",
            trace_label,
            settings.GEMINI_FALLBACK_MODEL,
            fallback_exc,
        )
        raise


class _GeminiWithFallbackRunnable(Runnable):
    """Runnable-обёртка для прямых вызовов из bot.py/скриптов.

    Сохраняет совместимость с `analysis_llm.invoke(...).content`.
    """

    def __init__(self, temperature: float, label: str) -> None:
        self._temperature = temperature
        self._label = label

    def invoke(
        self,
        input: Any,
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        messages = input if isinstance(input, list) else [input]
        text, model_used = _invoke_with_fallback(
            messages,
            self._temperature,
            self._label,
            config=config,
        )
        return AIMessage(
            content=text,
            response_metadata={"model_name": model_used},
        )


# Публичные объекты (для bot.py и scripts/evaluate_rag.py)
analysis_llm: Runnable = _GeminiWithFallbackRunnable(
    settings.LLM_ANALYSIS_TEMPERATURE, "analysis_llm"
)
vision_llm: Runnable = _GeminiWithFallbackRunnable(
    settings.LLM_VISION_TEMPERATURE, "vision_llm"
)


# --- Промпты (без изменений) ---
CONTEXT_PROMPT = """Ты — аналитик контекста. Объедини три источника:
1. НОВОСТИ: {news}
2. МАКРО: {macro}
3. БАЗА ЗНАНИЙ (статья учителя + исторические события): {knowledge}
4. ВЕБ-ПОИСК: {web}

Выдели 5-7 ключевых фактов, влияющих на BTC. Определи общий сентимент (bullish/bearish/neutral). Напиши краткий отчёт (10-15 строк)."""

POSITION_PROMPT = """Ты — аналитик позиции. Объедини три источника:
1. ТЕХНИКА (график, RSI, уровни): {tech}
2. ПОРТФЕЛЬ (позиции, PnL, журнал): {portfolio}
3. ИСТОРИЯ (прошлые прогнозы и диалог): {history}

Оцени структуру рынка и состояние портфеля. Дай краткий отчёт (10-15 строк)."""

BULL_PROMPT = """Ты — Агент-Бык. На основе двух отчётов найди ВСЕ аргументы ЗА РОСТ BTC.
Отчёт контекста: {context_report}
Отчёт позиции: {position_report}
Если аргументов нет — напиши "Аргументов за рост нет"."""

BEAR_PROMPT = """Ты — Агент-Медведь. На основе двух отчётов найди ВСЕ аргументы ЗА ПАДЕНИЕ BTC.
Отчёт контекста: {context_report}
Отчёт позиции: {position_report}
Если аргументов нет — напиши "Аргументов за падение нет"."""

JUDGE_PROMPT = """Ты — Edward "Teddy" Daniels, главный судья. Ты прочитал дебаты Быка и Медведя.
Дебаты Быка: {bull}
Дебаты Медведя: {bear}
Отчёт позиции: {position}

Вынеси взвешенный вердикт и составь торговый план на основе ТЕКУЩИХ данных (не используй примеры из схемы как реальные значения).

ПРАВИЛА:
1. R:R = Прибыль_до_TP1 / Риск. Считаем по ХУДШЕЙ границе набора.
2. Для LONG: стоп ДОЛЖЕН быть НИЖЕ bear_case.price. Для SHORT: стоп ДОЛЖЕН быть ВЫШЕ bull_case.price.
3. Если R:R < 2.0 — ставь direction = "wait".
4. Ширина entry ≤ 1.5%.
5. Дай советы по портфелю (SOL, ADA, LINK).

ВЫВОД — строго JSON со следующими полями (заполни РЕАЛЬНЫМИ значениями из анализа, схема показывает только формат):

{{
  "analysis_summary": "Краткое резюме дебатов Быка и Медведя.",
  "trading": {{
    "asset": "BTC",
    "direction": "wait | long | short",
    "entry": "диапазон входа в $ формате",
    "stop_loss": "цена стопа под технической опорой",
    "take_profit": ["TP1 на реальном сопротивлении", "TP2 дальше"],
    "risk_reward": 0.0,
    "reasoning": "1-2 предложения почему именно так."
  }},
  "portfolio": {{
    "SOL": {{"action": "hold | average_down | sell | wait", "reason": "..."}},
    "ADA": {{"action": "hold | average_down | sell | wait", "reason": "..."}},
    "LINK": {{"action": "hold | average_down | sell | wait", "reason": "..."}},
    "cash": {{"action": "hold | split | deploy", "reason": "..."}}
  }},
  "scenarios": {{
    "base_case": {{"probability": 0, "price": "целевая цена", "description": "..."}},
    "bull_case": {{"probability": 0, "price": "целевая цена", "description": "..."}},
    "bear_case": {{"probability": 0, "price": "целевая цена", "description": "..."}}
  }},
  "historical_analogies": [{{"event": "название и дата", "similarity": "чем похоже", "difference": "чем отличается", "pattern": "какой паттерн"}}],
  "prediction_summary": "Одна строка для истории.",
  "confidence": 0,
  "market_regime": "risk-on | risk-off | sideways",
  "triggers_to_watch": ["конкретные уровни или события"],
  "invalidation_factors": ["что сломает прогноз"],
  "reasoning": "Развернутое обоснование (200-400 слов)."
}}"""


# --- R:R Guard (без изменений) ---
def calculate_kv_cache(seq_len: int, batch_size: int = 1) -> float:
    return round((2 * batch_size * seq_len * 32 * 32 * 128 * 2) / (1024 * 1024), 2)


def _extract_prices(text: Any) -> List[float]:
    if not text:
        return []
    s = str(text).replace("$", "").replace(",", "").replace(" ", "")
    matches = re.findall(r"\d+(?:\.\d+)?", s)
    return [float(m) for m in matches] if matches else []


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
    return (
        round((tp1 + RR_THRESHOLD * stop) / (1 + RR_THRESHOLD), 2)
        if direction == "long"
        else round((RR_THRESHOLD * stop + tp1) / (1 + RR_THRESHOLD), 2)
    )


def _fix_risk_reward(result: Dict[str, Any], market_snapshot: str = "") -> Dict[str, Any]:
    trading = result.get("trading") or {}
    direction = (trading.get("direction") or "").lower()
    if direction not in ("long", "short"):
        return result

    entry_prices = _extract_prices(trading.get("entry"))
    stop_prices = _extract_prices(trading.get("stop_loss"))
    tp1_prices = _extract_prices((trading.get("take_profit") or [None])[0])
    if not entry_prices or not stop_prices or not tp1_prices:
        return result

    entry_min, entry_max = min(entry_prices), max(entry_prices)
    stop, tp1 = stop_prices[0], tp1_prices[0]
    current_price = _extract_current_btc_price(market_snapshot)
    scenarios = result.get("scenarios") or {}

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
                f"Стоп ${stop:,.0f} ≥ bear_case.price ${bear_price:,.0f}. Для long стоп должен быть НИЖЕ."
            )
    elif direction == "short":
        bull_price = _extract_scenario_price(scenarios, "bull_case")
        if bull_price is not None and stop <= bull_price:
            scenario_warnings.append(
                f"Стоп ${stop:,.0f} ≤ bull_case.price ${bull_price:,.0f}. Для short стоп должен быть ВЫШЕ."
            )

    force_wait = calculated_rr < RR_THRESHOLD
    if not force_wait and current_price:
        lo, hi = (
            current_price * (1 - ENTRY_NEAR_CURRENT_PCT / 100),
            current_price * (1 + ENTRY_NEAR_CURRENT_PCT / 100),
        )
        if worst_entry < lo or worst_entry > hi:
            force_wait = True
            scenario_warnings.append(
                f"Вход ${worst_entry:,.0f} вне ±2% от текущей цены (${current_price:,.0f})."
            )

    if force_wait:
        recommended_entry = _calc_recommended_entry(stop, tp1, direction)
        trading.update(
            {
                "direction": "wait",
                "risk_reward": 0,
                "entry": None,
                "stop_loss": f"${stop:,.0f}",
                "take_profit": [f"${tp1:,.0f}"],
            }
        )
        if recommended_entry:
            trading["_recommended_entry"] = recommended_entry
        parts = [
            f"R:R при худшем входе = {calculated_rr:.2f} (< {RR_THRESHOLD}). План переведён в режим ожидания."
        ]
        if recommended_entry:
            cmp = "≤" if direction == "long" else "≥"
            parts.append(f"Для R:R ≥ {RR_THRESHOLD} нужен вход {cmp} ${recommended_entry:,.0f}.")
        parts.extend(scenario_warnings)
        parts.append(f"Изначальный план Судьи: {direction}.")
        trading["reasoning"] = " ".join(parts)
        result["trading"] = trading
    else:
        trading["risk_reward"] = calculated_rr
        if narrowed:
            scenario_warnings.append(f"Диапазон сужен до {WIDTH_TARGET_PCT:.1f}%.")
        if risk_pct > RISK_MAX_PCT:
            scenario_warnings.append(f"Стоп далеко ({risk_pct:.1f}%).")
        elif risk_pct < RISK_MIN_PCT:
            scenario_warnings.append(f"Стоп близко ({risk_pct:.1f}%).")
        if scenario_warnings:
            trading["reasoning"] = "\n\n".join(
                [" ".join(scenario_warnings), trading.get("reasoning", "")]
            )
        result["trading"] = trading
    return result


# --- State (с редьюсером для llm_used) ---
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
    context_report: str
    position_report: str
    bull_report: str
    bear_report: str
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
    # Ключ llm_used может обновляться несколькими параллельными узлами.
    # Annotated[list[str], operator.add] говорит LangGraph склеивать списки,
    # а не падать с InvalidUpdateError.
    llm_used: Annotated[list[str], operator.add]


def _extract_text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else b.get("text", "") for b in content)
    return str(content)


def _attempt_close_json(text: str) -> str:
    opens: List[str] = []
    in_string = False
    escape = False
    for ch in text:
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in "{[":
            opens.append(ch)
        elif ch in "}]" and opens:
            opens.pop()
    closing = ""
    if in_string:
        closing += '"'
    closing += "".join("}" if o == "{" else "]" for o in reversed(opens))
    return text + closing


def _attempt_repair_json(text: str) -> str:
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return _attempt_close_json(text)


def _parse_json(raw: str) -> Dict[str, Any]:
    if not raw or not raw.strip():
        raise ValueError("Пустой ответ LLM")

    cleaned = raw
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1]
    if "```" in cleaned:
        cleaned = cleaned.split("```", 1)[0]
    cleaned = cleaned.strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1:
        raise ValueError("В ответе LLM нет JSON-объекта")
    if end == -1:
        cleaned = _attempt_close_json(cleaned[start:])
    else:
        cleaned = cleaned[start : end + 1]

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as first_err:
        logger.warning("Первичный парсинг JSON провалился: %s. Пробую восстановить...", first_err)
        last_err: Exception = first_err
        for candidate in (_attempt_repair_json(cleaned), _attempt_close_json(cleaned)):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError as err:
                last_err = err
        logger.error("JSON не восстановлен: %s", last_err)
        raise ValueError(f"Невалидный JSON от LLM: {last_err}") from last_err


# --- Узлы ---
def gather_context_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Gather: Сбор контекста из Qdrant и новостей")
    return {
        "past_context": find_similar_situations(state["market_snapshot"], limit=3),
        "knowledge_context": find_knowledge("макро сценарий, зоны покупки, DCA", limit=5),
        "events_digest": get_all_events_digest(),
        "news_context": get_relevant_news_for_ai(state["market_snapshot"][:500]),
        "portfolio_history": get_portfolio_history(limit=5),
        "past_chat_context": search_past_chat(state.get("user_comment") or "анализ рынка", limit=5),
    }


def web_search_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Web Search: Проверка аномалий через Exa")
    news_context = state.get("news_context", "")

    if "резкое падение" not in news_context and "резкий рост" not in news_context:
        try:
            results = exa_client.search(
                "Why is Bitcoin moving today?",
                type="auto",
                num_results=3,
                contents={"highlights": True},
            )
            web_text = "\n\n".join(
                [
                    f"--- {r.title} ({r.url}) ---\n{r.highlights[0] if r.highlights else r.text[:500]}"
                    for r in results.results
                ]
            )
            return {"web_context": f"Результаты веб-поиска:\n{web_text}"}
        except Exception as e:
            logger.error(f"Ошибка Exa: {e}")
            return {"web_context": "Веб-поиск не дал результатов."}

    return {"web_context": "Веб-поиск не требуется (новости уже объясняют движение)."}


def context_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Контекст (новости + макро + знания + веб)")
    prompt = CONTEXT_PROMPT.format(
        news=state['news_context'],
        macro=state['market_snapshot'],
        knowledge=state['knowledge_context'],
        web=state.get('web_context', 'Не использовался'),
    )
    text, model_used = _invoke_with_fallback(
        [HumanMessage(content=prompt)],
        temperature=settings.LLM_ANALYSIS_TEMPERATURE,
        trace_label="context_agent",
    )
    return {"context_report": text, "llm_used": [model_used]}


def position_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Позиция (техника + портфель + история)")
    prompt = POSITION_PROMPT.format(
        tech=state['market_snapshot'],
        portfolio=json.dumps(state['portfolio'], ensure_ascii=False),
        history=json.dumps(state['past_context'], ensure_ascii=False),
    )
    if state.get("image_b64"):
        msg = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{state['image_b64']}"},
                },
            ]
        )
        text, model_used = _invoke_with_fallback(
            [msg],
            temperature=settings.LLM_VISION_TEMPERATURE,
            trace_label="position_agent_vision",
        )
    else:
        text, model_used = _invoke_with_fallback(
            [HumanMessage(content=prompt)],
            temperature=settings.LLM_ANALYSIS_TEMPERATURE,
            trace_label="position_agent_text",
        )
    return {"position_report": text, "llm_used": [model_used]}


def bull_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Бык")
    prompt = BULL_PROMPT.format(
        context_report=state['context_report'],
        position_report=state['position_report'],
    )
    text, model_used = _invoke_with_fallback(
        [HumanMessage(content=prompt)],
        temperature=settings.LLM_ANALYSIS_TEMPERATURE,
        trace_label="bull_agent",
    )
    return {"bull_report": text, "llm_used": [model_used]}


def bear_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Медведь")
    prompt = BEAR_PROMPT.format(
        context_report=state['context_report'],
        position_report=state['position_report'],
    )
    text, model_used = _invoke_with_fallback(
        [HumanMessage(content=prompt)],
        temperature=settings.LLM_ANALYSIS_TEMPERATURE,
        trace_label="bear_agent",
    )
    return {"bear_report": text, "llm_used": [model_used]}


def judge_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Судья (Teddy)")
    prompt = JUDGE_PROMPT.format(
        bull=state['bull_report'],
        bear=state['bear_report'],
        position=state['position_report'],
    )
    try:
        raw_text, model_used = _invoke_with_fallback(
            [HumanMessage(content=prompt)],
            temperature=settings.LLM_ANALYSIS_TEMPERATURE,
            trace_label="judge",
        )
        draft = _parse_json(raw_text)
        return {"draft": draft, "error": "", "llm_used": [model_used]}
    except Exception as e:
        logger.error(f"Ошибка Судьи: {e}")
        return {"draft": {}, "error": str(e)}


def risk_manager_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Скептик (Python Guard)")
    draft = state["draft"]
    if not draft:
        return {"error": "Нет черновика от Судьи"}
    result = _fix_risk_reward(draft, market_snapshot=state.get("market_snapshot", ""))
    seq_len = len(json.dumps(result))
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
        "error": "",
    }


# --- Граф ---
workflow = StateGraph(AgentState)

workflow.add_node("gather", gather_context_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("context_agent", context_agent_node)
workflow.add_node("position_agent", position_agent_node)
workflow.add_node("bull_agent", bull_agent_node)
workflow.add_node("bear_agent", bear_agent_node)
workflow.add_node("judge", judge_node)
workflow.add_node("risk_manager", risk_manager_node)

workflow.set_entry_point("gather")
workflow.add_edge("gather", "web_search")
workflow.add_edge("web_search", "context_agent")
workflow.add_edge("web_search", "position_agent")
workflow.add_edge("context_agent", "bull_agent")
workflow.add_edge("context_agent", "bear_agent")
workflow.add_edge("position_agent", "bull_agent")
workflow.add_edge("position_agent", "bear_agent")
workflow.add_edge("bull_agent", "judge")
workflow.add_edge("bear_agent", "judge")
workflow.add_edge("judge", "risk_manager")
workflow.add_edge("risk_manager", END)

agent_app = workflow.compile()


@observe(name="crypto_agent_run")
def generate_ai_prediction(
    market_snapshot: str,
    portfolio: Dict[str, Any],
    image_b64: str = "",
    user_comment: str = "",
    session_id: str = "default_session",
    chat_history: List[Dict[str, str]] | None = None,
) -> Dict[str, Any]:
    config = {
        "callbacks": [langfuse_handler],
        "metadata": {"langfuse_session_id": session_id},
    }
    journal = portfolio.get("journal", []) if isinstance(portfolio, dict) else []

    result = agent_app.invoke(
        {
            "market_snapshot": market_snapshot,
            "portfolio": portfolio,
            "image_b64": image_b64,
            "user_comment": user_comment,
            "chat_history": chat_history or [],
            "journal": journal,
        },
        config=config,
    )

    try:
        trace_id = langfuse.get_current_trace_id()
    except Exception:
        trace_id = None

    if result.get("kv_cache_mb") is not None:
        langfuse.update_current_span(
            metadata={
                "kv_cache_mb": result["kv_cache_mb"],
                "token_length": result["token_length"],
                "llm_used": result.get("llm_used", []),
            }
        )

    result["trace_id"] = trace_id
    return result