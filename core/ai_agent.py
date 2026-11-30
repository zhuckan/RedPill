"""Тонкий оркестратор LangGraph-агента. Вся логика — в подмодулях."""
import copy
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
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from config import settings
from core import prompts
from core.news_parser import get_relevant_news_for_ai
from core.rag_memory import (
    find_knowledge, find_similar_situations, get_all_events_digest,
    get_portfolio_history, search_past_chat,
)

logger = logging.getLogger(__name__)

langfuse = Langfuse(
    public_key=settings.LANGFUSE_PUBLIC_KEY,
    secret_key=settings.LANGFUSE_SECRET_KEY,
    host=settings.LANGFUSE_HOST,
)
langfuse_handler = CallbackHandler()
exa_client = Exa(api_key=settings.EXA_API_KEY)

# R:R
RR_THRESHOLD = 2.0
WIDTH_MAX_PCT = 2.0
WIDTH_TARGET_PCT = 0.8
RISK_MIN_PCT = 1.0
RISK_MAX_PCT = 3.5
ENTRY_NEAR_CURRENT_PCT = 2.0

_TRANSIENT_EXCEPTIONS: Tuple[type, ...] = (GoogleAPIError, ResourceExhausted, ServiceUnavailable)
try:
    from google.genai.errors import APIError as _GenAIAPIError
    _TRANSIENT_EXCEPTIONS = _TRANSIENT_EXCEPTIONS + (_GenAIAPIError,)
except ImportError:
    pass

_TRANSIENT_NAMES = {
    "APIError", "ServerError", "ClientError", "ServiceUnavailable",
    "ResourceExhausted", "GoogleAPIError", "DeadlineExceeded",
    "TimeoutError", "ConnectionError", "ReadTimeout",
}


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, _TRANSIENT_EXCEPTIONS) or exc.__class__.__name__ in _TRANSIENT_NAMES


@retry(retry=retry_if_exception(_is_transient),
       wait=wait_exponential_jitter(initial=settings.LLM_RETRY_INITIAL_WAIT,
                                    max=settings.LLM_RETRY_MAX_WAIT),
       stop=stop_after_attempt(settings.LLM_PRIMARY_RETRY_ATTEMPTS), reraise=True)
def _invoke_primary(llm, messages, config=None):
    return llm.invoke(messages, config=config)


@retry(retry=retry_if_exception(_is_transient),
       wait=wait_exponential_jitter(initial=settings.LLM_RETRY_INITIAL_WAIT,
                                    max=settings.LLM_RETRY_MAX_WAIT),
       stop=stop_after_attempt(settings.LLM_FALLBACK_RETRY_ATTEMPTS), reraise=True)
def _invoke_fallback(llm, messages, config=None):
    return llm.invoke(messages, config=config)


def _build_gemini(model: str, temperature: float) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model, api_key=settings.GEMINI_API_KEY,
        temperature=temperature, timeout=settings.LLM_TIMEOUT_SECONDS,
        max_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
    )


def _invoke_with_fallback(messages, temperature, trace_label="llm", config=None) -> Tuple[str, str]:
    primary = _build_gemini(settings.GEMINI_PRIMARY_MODEL, temperature)
    fallback = _build_gemini(settings.GEMINI_FALLBACK_MODEL, temperature)
    try:
        resp = _invoke_primary(primary, messages, config)
        logger.info("%s: primary %s", trace_label, settings.GEMINI_PRIMARY_MODEL)
        return _extract_text(resp.content), settings.GEMINI_PRIMARY_MODEL
    except Exception as e:
        if not _is_transient(e):
            logger.error("%s: NOT transient (%s)", trace_label, e.__class__.__name__)
            raise
        logger.warning("%s: primary down (%s) → fallback %s",
                       trace_label, e.__class__.__name__, settings.GEMINI_FALLBACK_MODEL)
    try:
        resp = _invoke_fallback(fallback, messages, config)
        logger.info("%s: fallback %s", trace_label, settings.GEMINI_FALLBACK_MODEL)
        return _extract_text(resp.content), settings.GEMINI_FALLBACK_MODEL
    except Exception as e:
        logger.error("%s: fallback failed: %s", trace_label, e)
        raise


class _GeminiWithFallbackRunnable(Runnable):
    def __init__(self, temperature: float, label: str) -> None:
        self._temperature = temperature
        self._label = label

    def invoke(self, input, config=None, **kwargs) -> AIMessage:
        msgs = input if isinstance(input, list) else [input]
        text, model = _invoke_with_fallback(msgs, self._temperature, self._label, config=config)
        return AIMessage(content=text, response_metadata={"model_name": model})


analysis_llm: Runnable = _GeminiWithFallbackRunnable(settings.LLM_ANALYSIS_TEMPERATURE, "analysis_llm")
vision_llm: Runnable = _GeminiWithFallbackRunnable(settings.LLM_VISION_TEMPERATURE, "vision_llm")


# --- R:R Guard ---
def calculate_kv_cache(seq_len: int, batch_size: int = 1) -> float:
    return round((2 * batch_size * seq_len * 32 * 32 * 128 * 2) / (1024 * 1024), 2)


def _extract_prices(text: Any) -> List[float]:
    if not text:
        return []
    s = str(text).replace("$", "").replace(",", "").replace(" ", "")
    m = re.findall(r"\d+(?:\.\d+)?", s)
    return [float(x) for x in m] if m else []


def _extract_current_btc_price(market_snapshot: str) -> Optional[float]:
    m = re.search(r"BTC[:\s]+[$]?([\d,]+(?:\.\d+)?)", market_snapshot or "")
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


def _calc_rr(entry: float, stop: float, tp1: float, direction: str) -> Optional[float]:
    risk = (entry - stop) if direction == "long" else (stop - entry)
    reward = (tp1 - entry) if direction == "long" else (entry - tp1)
    return round(reward / risk, 2) if risk > 0 and reward > 0 else None


def _calc_recommended_entry(stop: float, tp1: float, direction: str) -> Optional[float]:
    return (round((tp1 + RR_THRESHOLD * stop) / (1 + RR_THRESHOLD), 2) if direction == "long"
            else round((RR_THRESHOLD * stop + tp1) / (1 + RR_THRESHOLD), 2))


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
    calc_rr = _calc_rr(worst_entry, stop, tp1, direction) or 0.0

    warnings: List[str] = []
    if direction == "long":
        bear = _extract_scenario_price(scenarios, "bear_case")
        if bear is not None and stop >= bear:
            warnings.append(f"Стоп ${stop:,.0f} >= bear_case ${bear:,.0f} — для long должен быть ниже.")
    elif direction == "short":
        bull = _extract_scenario_price(scenarios, "bull_case")
        if bull is not None and stop <= bull:
            warnings.append(f"Стоп ${stop:,.0f} <= bull_case ${bull:,.0f} — для short должен быть выше.")

    force_wait = calc_rr < RR_THRESHOLD
    if not force_wait and current_price:
        lo, hi = current_price * (1 - ENTRY_NEAR_CURRENT_PCT / 100), current_price * (1 + ENTRY_NEAR_CURRENT_PCT / 100)
        if worst_entry < lo or worst_entry > hi:
            force_wait = True
            warnings.append(f"Вход ${worst_entry:,.0f} вне ±2% от текущей (${current_price:,.0f}).")

    if force_wait:
        rec = _calc_recommended_entry(stop, tp1, direction)
        trading.update({"direction": "wait", "risk_reward": 0, "entry": None,
                        "stop_loss": f"${stop:,.0f}", "take_profit": [f"${tp1:,.0f}"]})
        if rec:
            trading["_recommended_entry"] = rec
        parts = [f"R:R при худшем входе = {calc_rr:.2f} (< {RR_THRESHOLD}). Режим ожидания."]
        if rec:
            cmp = "<=" if direction == "long" else ">="
            parts.append(f"Для R:R >= {RR_THRESHOLD} нужен вход {cmp} ${rec:,.0f}.")
        parts.extend(warnings)
        parts.append(f"Изначально судья предлагал: {direction}.")
        trading["reasoning"] = " ".join(parts)
    else:
        trading["risk_reward"] = calc_rr
        if narrowed:
            warnings.append(f"Диапазон сужен до {WIDTH_TARGET_PCT:.1f}%.")
        if risk_pct > RISK_MAX_PCT:
            warnings.append(f"Стоп далеко ({risk_pct:.1f}%).")
        elif risk_pct < RISK_MIN_PCT:
            warnings.append(f"Стоп близко ({risk_pct:.1f}%).")
        if warnings:
            trading["reasoning"] = "\n\n".join([" ".join(warnings), trading.get("reasoning", "")])
    result["trading"] = trading
    return result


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
    llm_used: Annotated[list[str], operator.add]


def _extract_text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else b.get("text", "") for b in content)
    return str(content)


def _close_json(text: str) -> str:
    opens, in_s, esc = [], False, False
    for ch in text:
        if esc: esc = False; continue
        if ch == "\\": esc = True; continue
        if ch == '"': in_s = not in_s; continue
        if in_s: continue
        if ch in "{[": opens.append(ch)
        elif ch in "}]" and opens: opens.pop()
    closing = '"' if in_s else ""
    closing += "".join("}" if o == "{" else "]" for o in reversed(opens))
    return text + closing


def _parse_json(raw: str) -> Dict[str, Any]:
    if not raw or not raw.strip():
        raise ValueError("Пустой ответ LLM")
    c = raw
    if "```json" in c: c = c.split("```json", 1)[1]
    if "```" in c: c = c.split("```", 1)[0]
    c = c.strip()
    start = c.find("{")
    end = c.rfind("}")
    if start == -1:
        raise ValueError("Нет JSON-объекта")
    c = _close_json(c[start:]) if end == -1 else c[start:end + 1]
    try:
        return json.loads(c)
    except json.JSONDecodeError as e:
        logger.warning("JSON parse failed: %s. Repairing...", e)
        repaired = _close_json(re.sub(r",\s*([}\]])", r"\1", c))
        try:
            return json.loads(repaired)
        except json.JSONDecodeError as e2:
            raise ValueError(f"Невалидный JSON: {e2}") from e2


def gather_context_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Gather: Qdrant + news")
    return {
        "past_context": find_similar_situations(state["market_snapshot"], limit=3),
        "knowledge_context": find_knowledge("макро сценарий, зоны покупки, DCA, on-chain фазы", limit=6),
        "events_digest": get_all_events_digest(),
        "news_context": get_relevant_news_for_ai(state["market_snapshot"][:500]),
        "portfolio_history": get_portfolio_history(limit=5),
        "past_chat_context": search_past_chat(state.get("user_comment") or "анализ рынка", limit=5),
    }


def web_search_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Web Search: Exa")
    news = state.get("news_context", "")
    if "резкое падение" in news or "резкий рост" in news:
        return {"web_context": "Веб-поиск не требуется."}
    try:
        results = exa_client.search("Why is Bitcoin moving today?", type="auto",
                                    num_results=3, contents={"highlights": True})
        web_text = "\n\n".join(
            f"--- {r.title} ({r.url}) ---\n{r.highlights[0] if r.highlights else r.text[:500]}"
            for r in results.results
        )
        return {"web_context": f"Результаты веб-поиска:\n{web_text}"}
    except Exception as e:
        logger.error("Exa: %s", e)
        return {"web_context": "Веб-поиск недоступен."}


def context_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Context")
    prompt = prompts.CONTEXT_PROMPT.format(
        news=state['news_context'],
        macro=state['market_snapshot'],
        knowledge=state['knowledge_context'],
        web=state.get('web_context', 'Не использовался'),
        teacher_frame=prompts.TEACHER_FRAME,
    )
    text, model = _invoke_with_fallback([HumanMessage(content=prompt)],
                                        settings.LLM_ANALYSIS_TEMPERATURE, "context_agent")
    return {"context_report": text, "llm_used": [model]}


def position_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Position")
    prompt = prompts.POSITION_PROMPT.format(
        tech=state['market_snapshot'],
        portfolio=json.dumps(state['portfolio'], ensure_ascii=False),
        history=json.dumps(state['past_context'], ensure_ascii=False),
        teacher_frame=prompts.TEACHER_FRAME,
    )
    if state.get("image_b64"):
        msg = HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{state['image_b64']}"}},
        ])
        text, model = _invoke_with_fallback([msg], settings.LLM_VISION_TEMPERATURE, "position_vision")
    else:
        text, model = _invoke_with_fallback([HumanMessage(content=prompt)],
                                            settings.LLM_ANALYSIS_TEMPERATURE, "position_text")
    return {"position_report": text, "llm_used": [model]}


def bull_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Bull")
    prompt = prompts.BULL_PROMPT.format(
        context_report=state['context_report'],
        position_report=state['position_report'],
    )
    text, model = _invoke_with_fallback([HumanMessage(content=prompt)],
                                        settings.LLM_ANALYSIS_TEMPERATURE, "bull")
    return {"bull_report": text, "llm_used": [model]}


def bear_agent_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Bear")
    prompt = prompts.BEAR_PROMPT.format(
        context_report=state['context_report'],
        position_report=state['position_report'],
    )
    text, model = _invoke_with_fallback([HumanMessage(content=prompt)],
                                        settings.LLM_ANALYSIS_TEMPERATURE, "bear")
    return {"bear_report": text, "llm_used": [model]}


def judge_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Judge")
    prompt = prompts.JUDGE_PROMPT.format(
        bull=state['bull_report'],
        bear=state['bear_report'],
        position=state['position_report'],
        teacher_frame=prompts.TEACHER_FRAME,
    )
    try:
        raw, model = _invoke_with_fallback([HumanMessage(content=prompt)],
                                           settings.LLM_ANALYSIS_TEMPERATURE, "judge")
        return {"draft": _parse_json(raw), "error": "", "llm_used": [model]}
    except Exception as e:
        logger.error("Judge error: %s", e)
        return {"draft": {}, "error": str(e)}


def risk_manager_node(state: AgentState) -> Dict[str, Any]:
    logger.info("Agent: Risk Guard")
    draft = state["draft"]
    if not draft:
        return {"error": "Нет черновика от Судьи"}
    original = copy.deepcopy(draft)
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
        "_original_draft": original,  # для formatters
    }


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
    config = {"callbacks": [langfuse_handler], "metadata": {"langfuse_session_id": session_id}}
    journal = portfolio.get("journal", []) if isinstance(portfolio, dict) else []
    result = agent_app.invoke({
        "market_snapshot": market_snapshot, "portfolio": portfolio,
        "image_b64": image_b64, "user_comment": user_comment,
        "chat_history": chat_history or [], "journal": journal,
    }, config=config)
    try:
        trace_id = langfuse.get_current_trace_id()
    except Exception:
        trace_id = None
    if result.get("kv_cache_mb") is not None:
        langfuse.update_current_span(metadata={
            "kv_cache_mb": result["kv_cache_mb"],
            "token_length": result["token_length"],
            "llm_used": result.get("llm_used", []),
        })
    result["trace_id"] = trace_id
    try:
        langfuse.flush()
    except Exception as e:
        logger.warning("Langfuse flush: %s", e)
    return result