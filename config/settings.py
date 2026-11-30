import os
from dotenv import load_dotenv

load_dotenv()

# --- Secrets ---
TELEGRAM_TOKEN: str = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "")
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
EXA_API_KEY: str = os.getenv("EXA_API_KEY", "")
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")  # DEPRECATED

TELEGRAM_API_ID: int = int(os.getenv("TELEGRAM_API_ID", 0))
TELEGRAM_API_HASH: str = os.getenv("TELEGRAM_API_HASH", "")

LANGFUSE_PUBLIC_KEY: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY: str = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST: str = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# --- Gemini models ---
GEMINI_PRIMARY_MODEL: str = os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite")

# --- LLM retry / fallback ---
LLM_PRIMARY_RETRY_ATTEMPTS: int = int(os.getenv("LLM_PRIMARY_RETRY_ATTEMPTS", "1"))
LLM_FALLBACK_RETRY_ATTEMPTS: int = int(os.getenv("LLM_FALLBACK_RETRY_ATTEMPTS", "3"))
LLM_RETRY_INITIAL_WAIT: float = float(os.getenv("LLM_RETRY_INITIAL_WAIT", "1"))
LLM_RETRY_MAX_WAIT: float = float(os.getenv("LLM_RETRY_MAX_WAIT", "8"))
LLM_TIMEOUT_SECONDS: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "180"))
LLM_MAX_OUTPUT_TOKENS: int = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "8192"))
LLM_ANALYSIS_TEMPERATURE: float = float(os.getenv("LLM_ANALYSIS_TEMPERATURE", "0.3"))
LLM_VISION_TEMPERATURE: float = float(os.getenv("LLM_VISION_TEMPERATURE", "0.3"))

# --- Circuit breaker для Gemini ---
# После N подряд транзиентных ошибок primary — сразу идём на fallback
# в течение cooldown секунд, не тратя попытки.
LLM_CIRCUIT_FAILURE_THRESHOLD: int = int(os.getenv("LLM_CIRCUIT_FAILURE_THRESHOLD", "3"))
LLM_CIRCUIT_COOLDOWN_SECONDS: int = int(os.getenv("LLM_CIRCUIT_COOLDOWN_SECONDS", "60"))

# --- API endpoints ---
COINGECKO_MARKETS_URL = "https://api.coingecko.com/api/v3/coins/markets"
COINGECKO_GLOBAL_URL = "https://api.coingecko.com/api/v3/global"
BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
BINANCE_FUNDING_URL = "https://fapi.binance.com/fapi/v1/premiumIndex"
BINANCE_OI_URL = "https://fapi.binance.com/futures/data/openInterestHist"
FOREX_FACTORY_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
FEAR_GREED_URL = "https://api.alternative.me/fng/"

# --- Files ---
ASSETS_FILE = "assets.json"
PORTFOLIO_FILE = "portfolio.json"
CANDLES_CACHE_DB = "candles_cache.db"
NEWS_DIR = "knowledge_base/news"
MENTOR_ARTICLE_FILE = "knowledge_base/mentor/article_2026-10-28.md"
CHART_LEGEND_FILE = "knowledge_base/chart_legend.md"
QR_CODE_FILE = "telegram_login_qr.png"

# --- Telegram parser ---
TELEGRAM_SESSION_NAME = "redpill_news_session"
TELEGRAM_CHANNEL = "cryptoattack24"
TELEGRAM_DEVICE_MODEL = "MacBook Pro"
TELEGRAM_SYSTEM_VERSION = "macOS 15"
TELEGRAM_APP_VERSION = "4.15.2"
TELEGRAM_FETCH_LIMIT = 1000

# --- Qdrant ---
QDRANT_HOST = os.getenv("QDRANT_HOST", "http://localhost:6333")
QDRANT_TRADING_COLLECTION = "trading_memory"
QDRANT_NEWS_COLLECTION = "news_memory"
QDRANT_KNOWLEDGE_COLLECTION = "knowledge_memory"
QDRANT_PORTFOLIO_COLLECTION = "portfolio_history"
QDRANT_CHAT_HISTORY_COLLECTION = "chat_history_memory"
QDRANT_VECTOR_SIZE = 1024

# --- News ---
NEWS_TTL_DAYS = 90
NEWS_MAX_POINTS = 10000

# --- Chat history ---
CHAT_HISTORY_FILE = "knowledge_base/chat_history.json"
MAX_LOCAL_HISTORY = 20
CHAT_HISTORY_SEARCH_LIMIT = 5

# --- Candles ---
# Таймфреймы, для которых тянем OHLCV при каждом анализе.
# 15m/1h — тактика, 4h/1d — свинг, 1w — глобальный тренд.
CANDLE_TIMEFRAMES = ["15m", "1h", "4h", "1d", "1w"]
# Сколько свечей тянем на каждый таймфрейм (для индикаторов 200 нужно >= 200)
CANDLE_LIMIT = 250
# TTL кэша свечей в секундах (15m обновляется каждые 15 мин)
CANDLE_CACHE_TTL_SECONDS = {
    "15m": 60 * 14,
    "1h": 60 * 55,
    "4h": 60 * 60 * 3,
    "1d": 60 * 60 * 20,
    "1w": 60 * 60 * 24 * 5,
}

# --- RAG (hybrid search) ---
RAG_VECTOR_WEIGHT: float = float(os.getenv("RAG_VECTOR_WEIGHT", "0.6"))
RAG_KEYWORD_WEIGHT: float = float(os.getenv("RAG_KEYWORD_WEIGHT", "0.4"))
RAG_MMR_LAMBDA: float = float(os.getenv("RAG_MMR_LAMBDA", "0.7"))