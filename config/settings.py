import os
from dotenv import load_dotenv

# Загружаем переменные окружения из .env файла
load_dotenv()

# --- Секреты и ключи API ---
TELEGRAM_TOKEN: str = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "")
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
EXA_API_KEY: str = os.getenv("EXA_API_KEY", "")

# DEPRECATED: Groq больше не используется в пайплайне. Переменная оставлена
# только для обратной совместимости со старым кодом. Если grep по проекту
# не находит GROQ_API_KEY — строку можно безопасно удалить.
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

# Ключи для парсера Telegram (Telethon)
TELEGRAM_API_ID: int = int(os.getenv("TELEGRAM_API_ID", 0))
TELEGRAM_API_HASH: str = os.getenv("TELEGRAM_API_HASH", "")

# Ключи для Langfuse (мониторинг)
LANGFUSE_PUBLIC_KEY: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY: str = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST: str = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# --- Модели Gemini (единственный провайдер LLM) ---
# Основная модель: огромные бесплатные лимиты, используется и для текста, и для vision
GEMINI_PRIMARY_MODEL: str = os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash-lite")
# Резервная модель: отдельная модель с такими же лимитами — нагрузка на неё часто ниже
GEMINI_FALLBACK_MODEL: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite")

# --- Параметры вызовов LLM (retry / fallback / temperature) ---
# Сколько раз пробуем каждый LLM до перехода на fallback / выброса ошибки
LLM_RETRY_ATTEMPTS: int = int(os.getenv("LLM_RETRY_ATTEMPTS", "3"))
# Стартовая пауза между retry-попытками (сек), далее растёт экспоненциально
LLM_RETRY_INITIAL_WAIT: float = float(os.getenv("LLM_RETRY_INITIAL_WAIT", "2"))
# Максимальная пауза между retry-попытками (сек)
LLM_RETRY_MAX_WAIT: float = float(os.getenv("LLM_RETRY_MAX_WAIT", "10"))
# Таймаут одного HTTP-запроса к LLM (сек). Vision-запросы могут идти долго.
LLM_TIMEOUT_SECONDS: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "180"))
# Температура для текстового анализа (баланс стабильности и гибкости)
LLM_ANALYSIS_TEMPERATURE: float = float(os.getenv("LLM_ANALYSIS_TEMPERATURE", "0.3"))
# Температура для распознавания графиков (чуть ниже — меньше фантазий)
LLM_VISION_TEMPERATURE: float = float(os.getenv("LLM_VISION_TEMPERATURE", "0.3"))

# --- Эндпоинты API ---
COINGECKO_MARKETS_URL = "https://api.coingecko.com/api/v3/coins/markets"
COINGECKO_GLOBAL_URL = "https://api.coingecko.com/api/v3/global"
BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
BINANCE_FUNDING_URL = "https://fapi.binance.com/fapi/v1/premiumIndex"
BINANCE_OI_URL = "https://fapi.binance.com/futures/data/openInterestHist"
FOREX_FACTORY_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
FEAR_GREED_URL = "https://api.alternative.me/fng/"

# --- Пути к локальным файлам ---
ASSETS_FILE = "assets.json"
PORTFOLIO_FILE = "portfolio.json"
NEWS_DIR = "knowledge_base/news"
MENTOR_ARTICLE_FILE = "knowledge_base/mentor/article_2026-10-28.md"
CHART_LEGEND_FILE = "knowledge_base/chart_legend.md"
QR_CODE_FILE = "telegram_login_qr.png"

# --- Настройки Telegram-парсера ---
TELEGRAM_SESSION_NAME = "redpill_news_session"
TELEGRAM_CHANNEL = "cryptoattack24"
TELEGRAM_DEVICE_MODEL = "MacBook Pro"
TELEGRAM_SYSTEM_VERSION = "macOS 15"
TELEGRAM_APP_VERSION = "4.15.2"
TELEGRAM_FETCH_LIMIT = 1000

# --- Векторная база данных (Qdrant) ---
QDRANT_HOST = os.getenv("QDRANT_HOST", "http://localhost:6333")
QDRANT_TRADING_COLLECTION = "trading_memory"
QDRANT_NEWS_COLLECTION = "news_memory"
QDRANT_KNOWLEDGE_COLLECTION = "knowledge_memory"
QDRANT_PORTFOLIO_COLLECTION = "portfolio_history"
QDRANT_CHAT_HISTORY_COLLECTION = "chat_history_memory"
QDRANT_VECTOR_SIZE = 1024

# --- Ограничения для парсера новостей ---
NEWS_TTL_DAYS = 90
NEWS_MAX_POINTS = 10000

# --- Chat History ---
CHAT_HISTORY_FILE = "knowledge_base/chat_history.json"
MAX_LOCAL_HISTORY = 20
CHAT_HISTORY_SEARCH_LIMIT = 5