# gann_bot_v2.py
# Товарищ Ганн v2 — один файл.
# Углы Ганна (веер с фиксированной шкалой цена/бар) + зоны схождения + CCI + облако EMA + 4H (Т-Инвестиции)
# + цепочка ИИ (Grok -> Gemini) + журнал прогнозов с автоматической проверкой (/stats).
#
# Деплой: Amvera (long polling, без вебхука) или любой хостинг. Файл в репозитории называется main.py.
# Переменные окружения (минимум): BOT_TOKEN, а также GROQ_API_KEY, GEMINI_API_KEY и/или OPENROUTER_API_KEY (XAI_API_KEY — по желанию).
# Важно: ALLOWED_USER_IDS (через запятую; свой ID покажет /id), WEBHOOK_SECRET (случайная строка).
# Сертификаты Минцифры для MOEX ISS и Т-Инвестиций: RU_CA_PEM (текст) или RU_CA_B64 (base64) или RU_CA_BUNDLE (путь к файлу); RU_SSL_INSECURE=1 — без проверки (крайняя мера).
# Необязательно: MOEX_PROXY, TINKOFF_TOKEN, AI_PROXY (прокси только для запросов к ИИ), AI_ORDER, XAI_MODELS, GEMINI_MODELS,
# TELEGRAM_PROXY, OPENROUTER_MODELS, JOURNAL_PATH (по умолчанию /data/journal.json, если есть /data), REDIS_URL, WEBHOOK_URL.

import os
import re
import ssl
import json
import math
import time
import uuid
import secrets
import random
import asyncio
import threading
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, List, Dict, Tuple

import httpx
import numpy as np
import pandas as pd
from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import Command
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from aiohttp import web

# ====================== CONFIG ======================
BOT_TOKEN = os.getenv("BOT_TOKEN")
XAI_API_KEY = os.getenv("XAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
AI_PROXY = os.getenv("AI_PROXY") or None
MOEX_PROXY = os.getenv("MOEX_PROXY") or None      # необязательно: прокси для запросов к iss.moex.com      # например http://user:pass@host:port — только для запросов к ИИ
TINKOFF_TOKEN = os.getenv("TINKOFF_TOKEN")
REDIS_URL = os.getenv("REDIS_URL")

AI_ORDER = [x.strip().lower() for x in os.getenv("AI_ORDER", "groq,gemini,openrouter,grok").split(",") if x.strip()]
# Названия моделей меняются — держим их в переменных окружения; пробуются по порядку.
GROQ_MODELS = [x.strip() for x in os.getenv("GROQ_MODELS", "llama-3.3-70b-versatile,openai/gpt-oss-120b,llama-3.1-8b-instant").split(",") if x.strip()]
XAI_MODELS = [x.strip() for x in os.getenv("XAI_MODELS", os.getenv("XAI_MODEL", "grok-4.7,grok-4,grok-3-mini")).split(",") if x.strip()]
GEMINI_MODELS = [x.strip() for x in os.getenv("GEMINI_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite,gemini-2.0-flash").split(",") if x.strip()]
# Бесплатные модели OpenRouter меняются — сверьтесь с каталогом (фильтр :free); нерабочие названия просто пропускаются.
OPENROUTER_MODELS = [x.strip() for x in os.getenv("OPENROUTER_MODELS", "google/gemini-2.0-flash-exp:free,deepseek/deepseek-chat-v3-0324:free").split(",") if x.strip()]

def _ids(name: str) -> set:
    return {int(x) for x in re.findall(r"\d+", os.getenv(name, ""))}

ALLOWED_USER_IDS = _ids("ALLOWED_USER_IDS")
ADMIN_IDS = _ids("ADMIN_IDS") or ALLOWED_USER_IDS
USER_LIMIT_PER_HOUR = int(os.getenv("USER_LIMIT_PER_HOUR", "6"))
DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "150"))

WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET") or secrets.token_urlsafe(32)   # без переменной — случайный на время работы процесса
WEBHOOK_PATH = "/webhook"
PORT = int(os.getenv("PORT", 8080))
RAILWAY_DOMAIN = os.getenv("RAILWAY_PUBLIC_DOMAIN") or os.getenv("RAILWAY_STATIC_URL")
WEBHOOK_URL = os.getenv("WEBHOOK_URL") or (f"https://{RAILWAY_DOMAIN}{WEBHOOK_PATH}" if RAILWAY_DOMAIN else None)   # нет URL -> long polling

TI_BASE = "https://invest-public-api.tinkoff.ru/rest/tinkoff.public.invest.api.contract.v1."
# Сертификаты Минцифры (Russian Trusted Root CA / Sub CA) — для iss.moex.com и Т-Инвестиций. Три способа, можно сочетать:
RU_CA_BUNDLE = os.getenv("RU_CA_BUNDLE") or os.getenv("TINKOFF_CA_BUNDLE")   # 1) путь к .pem/.crt файлу в контейнере
RU_CA_PEM = os.getenv("RU_CA_PEM")                                           # 2) текст сертификата(ов) прямо в переменной (-----BEGIN CERTIFICATE----- ...)
RU_CA_B64 = os.getenv("RU_CA_B64")                                           # 3) то же, но в base64 (если хостинг ломает переносы строк)
RU_SSL_INSECURE = (os.getenv("RU_SSL_INSECURE") or os.getenv("TINKOFF_SSL_INSECURE") or "0") == "1"   # крайний случай: не проверять сертификат

GANN_UNIT_ATR = float(os.getenv("GANN_UNIT_ATR", "0.1"))           # шкала: 1x1 = 0.1 ATR за дневной бар
MIN_DAILY_BARS = int(os.getenv("MIN_DAILY_BARS", "260"))              # минимум завершённых дневных баров для разбора (EMA200 «прогревается»)
COST_PCT = float(os.getenv("COST_PCT", "0.12"))                    # издержки круга, % (для статистики журнала)
CACHE_TTL = 20 * 60
MSK = timezone(timedelta(hours=3))
TICKER_ALIAS = {"YNDX": "YDEX"}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gann")

# ====================== КЭШ ======================
_cache: Dict[str, Tuple[float, object]] = {}

def cache_get(key: str):
    item = _cache.get(key)
    if item and time.time() - item[0] < CACHE_TTL:
        return item[1]
    _cache.pop(key, None)
    return None

def cache_set(key: str, data):
    if len(_cache) > 300:
        for k in sorted(_cache, key=lambda x: _cache[x][0])[:100]:
            _cache.pop(k, None)
    _cache[key] = (time.time(), data)

# ====================== HTTP ======================
async def _http(method: str, url: str, *, headers=None, json_body=None, params=None,
                timeout: float = 30.0, verify=True, proxy: Optional[str] = None) -> Tuple[int, Optional[dict], str]:
    async with httpx.AsyncClient(timeout=timeout, verify=verify, proxy=proxy) as c:
        r = await c.request(method, url, headers=headers, json=json_body, params=params)
        try:
            data = r.json()
        except Exception:
            data = None
        return r.status_code, data, (r.text or "")[:300]

_ru_ctx = None

def _ru_load_text(ctx, text: str, name: str) -> int:
    """Достаёт все сертификаты из текста и грузит каждый отдельно. Терпит «слипшиеся» строки, пробелы вместо переносов,
    литералы \\n, кавычки — то, что часто делают хостинги с переменными окружения."""
    text = text.replace("\\n", "\n")
    blocks = re.findall(r"-----BEGIN CERTIFICATE-----(.*?)-----END CERTIFICATE-----", text, re.S)
    ok = 0
    for i, b in enumerate(blocks, 1):
        body = re.sub(r"[^A-Za-z0-9+/=]", "", b)
        pem = "-----BEGIN CERTIFICATE-----\n" + "\n".join(body[j:j + 64] for j in range(0, len(body), 64)) + "\n-----END CERTIFICATE-----\n"
        try:
            ctx.load_verify_locations(cadata=pem)
            ok += 1
        except Exception as e:
            logger.error(f"{name}: сертификат №{i} (длина {len(body)} симв.) не загрузился: {e}")
    if not blocks:
        logger.error(f"{name}: в значении нет блоков BEGIN/END CERTIFICATE")
    logger.info(f"{name}: найдено сертификатов {len(blocks)}, загружено {ok}")
    return ok

def _ru_verify():
    """SSL-контекст = обычные сертификаты (certifi) + сертификаты Минцифры из окружения. Без них — стандартная проверка."""
    global _ru_ctx
    if RU_SSL_INSECURE:
        return False
    if _ru_ctx is not None:
        return _ru_ctx
    if not (RU_CA_BUNDLE or RU_CA_PEM or RU_CA_B64):
        return True
    import base64
    import certifi
    ctx = ssl.create_default_context(cafile=certifi.where())
    loaded = 0
    if RU_CA_BUNDLE:
        if "BEGIN CERTIFICATE" in RU_CA_BUNDLE:      # в переменную с путём вставили сам текст — тоже принимаем
            loaded += _ru_load_text(ctx, RU_CA_BUNDLE, "RU_CA_BUNDLE")
        else:
            try:
                ctx.load_verify_locations(cafile=RU_CA_BUNDLE); loaded += 1
            except Exception as e:
                logger.error(f"RU_CA_BUNDLE (файл {RU_CA_BUNDLE[:80]!r}): не удалось загрузить: {e}")
    if RU_CA_PEM:
        loaded += _ru_load_text(ctx, RU_CA_PEM, "RU_CA_PEM")
    if RU_CA_B64:
        try:
            loaded += _ru_load_text(ctx, base64.b64decode(RU_CA_B64).decode("utf-8", "ignore"), "RU_CA_B64")
        except Exception as e:
            logger.error(f"RU_CA_B64: не удалось раскодировать: {e}")
    logger.info(f"Сертификаты Минцифры: загружено {loaded}; всего CA в хранилище: {len(ctx.get_ca_certs())}")
    if loaded == 0:
        logger.error("Ни один сертификат Минцифры не загружен — проверка по-прежнему будет падать")
    _ru_ctx = ctx
    return ctx

_ti_verify = _ru_verify   # старое имя

async def ti_call(method: str, body: dict) -> Tuple[int, Optional[dict], str]:
    try:
        return await _http("POST", TI_BASE + method, headers={"Authorization": f"Bearer {TINKOFF_TOKEN}"},
                           json_body=body, timeout=30, verify=_ti_verify())
    except Exception as e:
        if "CERTIFICATE_VERIFY_FAILED" in str(e):
            logger.error("Т-Инвестиции: сертификат не принят (корневой сертификат Минцифры). Задайте RU_CA_PEM / RU_CA_B64 / RU_CA_BUNDLE "
                         "или, как крайнюю меру, RU_SSL_INSECURE=1 (токен тогда передаётся без проверки сертификата).")
        raise

def _q(v: dict) -> float:
    return float(v.get("units", 0)) + float(v.get("nano", 0)) / 1e9

# ====================== MOEX ISS (дневки) ======================
async def moex_daily_iss(ticker: str, days: int = 900) -> Optional[pd.DataFrame]:
    key = f"moex:{ticker}:{days}"
    hit = cache_get(key)
    if hit is not None:
        return hit
    till = datetime.now(MSK).strftime("%Y-%m-%d")
    frm = (datetime.now(MSK) - timedelta(days=days)).strftime("%Y-%m-%d")
    if ticker == "IMOEX":
        url = "https://iss.moex.com/iss/engines/stock/markets/index/securities/IMOEX/candles.json"
    else:
        url = f"https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/{ticker}/candles.json"
    rows, cols, start = [], None, 0
    for _ in range(8):                              # ISS отдаёт максимум 500 строк за запрос
        st, data, _t = 0, None, ""
        for attempt in range(3):                    # ретрай с паузой на 429 / 5xx / сетевые сбои
            try:
                st, data, _t = await _http("GET", url, params={"from": frm, "till": till, "interval": 24, "start": start}, timeout=35, verify=_ru_verify(), proxy=MOEX_PROXY)
            except Exception as e:
                logger.error(f"MOEX {ticker}: {e}" + (" — сертификат не принят, задайте RU_CA_PEM / RU_CA_B64 / RU_CA_BUNDLE"
                                                      if "CERTIFICATE_VERIFY_FAILED" in str(e) else ""))
                if "CERTIFICATE_VERIFY_FAILED" in str(e) or attempt == 2:
                    return None
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            if st == 429 or st >= 500:
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            break
        if st != 200 or not data:
            logger.warning(f"MOEX ISS {ticker}: HTTP {st} {_t[:150]!r}")
            return None          # неполную историю (сбой на 2-й+ странице) не отдаём и не кэшируем
        block = data.get("candles") or {}
        cols = block.get("columns") or cols
        part = block.get("data") or []
        if not part:
            break
        rows += part
        start += len(part)
        if len(part) < 500:
            break
    if not rows or not cols:
        logger.warning(f"MOEX ISS {ticker}: пустой ответ")
        return None
    df = pd.DataFrame(rows, columns=cols).rename(columns={"begin": "time"})
    df["time"] = pd.to_datetime(df["time"])
    df = df[["time", "open", "high", "low", "close", "volume"]].sort_values("time").drop_duplicates("time").reset_index(drop=True)
    cache_set(key, df)
    return df

# ====================== Дневки: MOEX ISS, при неудаче — Т-Инвестиции ======================
async def ti_daily(ticker: str, days: int = 900) -> Optional[pd.DataFrame]:
    """Дневные свечи из Т-Инвестиций (запасной источник). Для CANDLE_INTERVAL_DAY максимум периода — 1 год."""
    if not TINKOFF_TOKEN or ticker == "IMOEX":
        return None
    key = f"tidaily:{ticker}:{days}"
    hit = cache_get(key)
    if hit is not None:
        return hit
    inst = await ti_instrument(ticker)
    if not inst:
        logger.warning(f"TI daily {ticker}: инструмент не найден")
        return None
    iid = inst.get("uid") or inst.get("figi")
    end = datetime.now(timezone.utc)
    rows: Dict[str, dict] = {}
    step = 360
    for k in range(math.ceil(days / step)):
        to = end - timedelta(days=step * k)
        frm = to - timedelta(days=step)
        try:
            st, data, _t = await ti_call("MarketDataService/GetCandles", {
                "instrumentId": iid, "from": frm.strftime("%Y-%m-%dT%H:%M:%SZ"), "to": to.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "interval": "CANDLE_INTERVAL_DAY"})
        except Exception as e:
            logger.error(f"TI daily {ticker}: {e}")
            return None          # неполную историю не кэшируем
        if st != 200 or not data:
            logger.warning(f"TI daily {ticker}: HTTP {st} {_t[:150]!r}")
            return None
        for c in data.get("candles", []):
            rows[c["time"]] = {"time": pd.to_datetime(c["time"]).tz_localize(None), "open": _q(c["open"]), "high": _q(c["high"]),
                               "low": _q(c["low"]), "close": _q(c["close"]), "volume": int(c.get("volume", 0))}
    if not rows:
        return None
    df = pd.DataFrame(list(rows.values())).sort_values("time").drop_duplicates("time").reset_index(drop=True)
    cache_set(key, df)
    return df

async def moex_daily(ticker: str, days: int = 900) -> Optional[pd.DataFrame]:
    df = await moex_daily_iss(ticker, days)
    if df is not None and len(df) > 0:
        return df
    logger.warning(f"{ticker}: MOEX ISS не отдал данные, пробую Т-Инвестиции")
    return await ti_daily(ticker, days)

def completed_bars(df: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[float]]:
    """Сигналы считаем только по ЗАВЕРШЁННЫМ дневным барам: бар с сегодняшней датой (MSK) ещё живой и перерисовывается.
    Возвращает (df без сегодняшнего бара, живая цена последнего бара или None, если сегодняшнего бара нет)."""
    today = datetime.now(MSK).date()
    live = None
    if len(df) and df["time"].iloc[-1].date() >= today:
        live = float(df["close"].iloc[-1])
        df = df.iloc[:-1].reset_index(drop=True)
    return df, live

# ====================== Т-ИНВЕСТИЦИИ (4H) ======================
async def ti_instrument(ticker: str) -> Optional[dict]:
    """Точный поиск акции на TQBR в рублях. Никаких «первый попавшийся инструмент»."""
    if not TINKOFF_TOKEN:
        return None
    key = f"inst:{ticker}"
    hit = cache_get(key)
    if hit is not None:
        return hit or None
    def ok(i: dict) -> bool:
        return (i.get("ticker", "").upper() == ticker and i.get("classCode") == "TQBR"
                and str(i.get("currency", "")).lower() == "rub")
    inst = None
    try:
        st, data, _t = await ti_call("InstrumentsService/ShareBy",
                                     {"idType": "INSTRUMENT_ID_TYPE_TICKER", "classCode": "TQBR", "id": ticker})
        cand = (data or {}).get("instrument") if st == 200 else None
        if cand and ok(cand):
            inst = cand
        if inst is None:
            st, data, _t = await ti_call("InstrumentsService/FindInstrument",
                                         {"query": ticker, "instrumentKind": "INSTRUMENT_TYPE_SHARE"})
            for i in (data or {}).get("instruments", []) if st == 200 else []:
                if ok(i):
                    inst = i
                    break
    except Exception as e:
        logger.error(f"instrument {ticker}: {e}")
        return None
    res = {"figi": inst.get("figi"), "uid": inst.get("uid"), "lot": inst.get("lot")} if inst else None
    cache_set(key, res or {})
    return res

async def ti_4h(ticker: str, days: int = 120) -> Optional[pd.DataFrame]:
    """4-часовые свечи. Для CANDLE_INTERVAL_4_HOUR максимум периода запроса — 1 месяц, поэтому окна по 28 дней."""
    if not TINKOFF_TOKEN:
        return None
    key = f"4h:{ticker}:{days}"
    hit = cache_get(key)
    if hit is not None:
        return hit
    inst = await ti_instrument(ticker)
    if not inst:
        return None
    iid = inst.get("uid") or inst.get("figi")
    end = datetime.now(timezone.utc)
    rows: Dict[str, dict] = {}
    step = 28
    for k in range(math.ceil(days / step)):
        to = end - timedelta(days=step * k)
        frm = to - timedelta(days=step)
        try:
            st, data, _t = await ti_call("MarketDataService/GetCandles", {
                "instrumentId": iid, "from": frm.strftime("%Y-%m-%dT%H:%M:%SZ"), "to": to.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "interval": "CANDLE_INTERVAL_4_HOUR"})
        except Exception as e:
            logger.error(f"4H {ticker}: {e}")
            break
        if st != 200 or not data:
            logger.warning(f"4H {ticker}: HTTP {st}")
            break
        for c in data.get("candles", []):
            rows[c["time"]] = {"time": pd.to_datetime(c["time"]), "open": _q(c["open"]), "high": _q(c["high"]),
                               "low": _q(c["low"]), "close": _q(c["close"]), "volume": int(c.get("volume", 0))}
    if not rows:
        return None
    df = pd.DataFrame(list(rows.values())).sort_values("time").reset_index(drop=True)
    cache_set(key, df)
    return df

# ====================== ИНДИКАТОРЫ ======================
def calc_ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def calc_atr(df: pd.DataFrame, n: int = 20) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def calc_cci(df: pd.DataFrame, n: int = 20) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    sma = tp.rolling(n).mean()
    mad = tp.rolling(n).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (tp - sma) / (0.015 * mad)

def find_pivots(df: pd.DataFrame, left: int = 5, right: int = 5) -> List[dict]:
    """Только подтверждённые пивоты (нужно right баров справа), поэтому последние бары пивотами не бывают."""
    out, hi, lo = [], df["high"].values, df["low"].values
    for i in range(left, len(df) - right):
        if hi[i] == max(hi[i - left:i + right + 1]):
            out.append({"type": "high", "idx": i, "price": float(hi[i]), "time": df["time"].iloc[i]})
        if lo[i] == min(lo[i - left:i + right + 1]):
            out.append({"type": "low", "idx": i, "price": float(lo[i]), "time": df["time"].iloc[i]})
    return out

RATIOS = {"4x1": 4.0, "2x1": 2.0, "1x1": 1.0, "1x2": 0.5, "1x4": 0.25}

def fan_lines(df: pd.DataFrame, piv: List[dict], unit, max_age: int = 250) -> List[dict]:
    """Веер Ганна с ФИКСИРОВАННОЙ шкалой: цена линии на текущем баре = пивот ± k * unit * (баров от пивота).
    unit — цена за бар для 1x1. Если передан ряд (pd.Series), шкала берётся НА БАРЕ ПИВОТА и больше не меняется,
    поэтому линии и зоны не «плывут» при смене текущего ATR. Если число — одна шкала для всех пивотов (старое поведение)."""
    last = len(df) - 1
    highs = [p for p in piv if p["type"] == "high" and last - p["idx"] <= max_age][-4:]
    lows = [p for p in piv if p["type"] == "low" and last - p["idx"] <= max_age][-4:]
    out = []
    for p in highs + lows:
        bars = last - p["idx"]
        if bars < 3:
            continue
        u = float(unit.iloc[p["idx"]]) if hasattr(unit, "iloc") else float(unit)
        if not (u > 0):                                  # ATR на раннем пивоте ещё не определён
            continue
        sign = 1 if p["type"] == "low" else -1
        for name, k in RATIOS.items():
            out.append({"pivot": p["idx"], "from": p["type"], "name": name, "price": p["price"] + sign * k * u * bars,
                        "date": p["time"].strftime("%d.%m.%Y"), "pp": p["price"], "slope": sign * k * u})
    return out

def confluence_zones(lines: List[dict], price: float, atr: float, span: float = 0.06, top: int = 3,
                      tol_atr: float = 0.15, min_strength: int = 4) -> List[dict]:
    """Зона схождения: >=4 линии от РАЗНЫХ пивотов в пределах 0.15 ATR; рядом с ценой (±span).
    Пороги подобраны так, чтобы на случайном блуждании такая зона была примерно в 1 дне из 4 (при мягких порогах она есть почти всегда)."""
    near = sorted((l for l in lines if abs(l["price"] - price) / price <= span), key=lambda x: x["price"])
    zones, cur = [], []
    tol = tol_atr * atr
    for l in near:
        if cur and l["price"] - cur[-1]["price"] > tol:
            zones.append(cur); cur = []
        cur.append(l)
    if cur:
        zones.append(cur)
    res = []
    for z in zones:
        if len({l["pivot"] for l in z}) >= min_strength:
            res.append({"price": float(np.mean([l["price"] for l in z])), "strength": len({l["pivot"] for l in z}),
                        "lines": [f"{l['name']} от {l['from']} {l['date']}" for l in z][:4]})
    res.sort(key=lambda z: (-z["strength"], abs(z["price"] - price)))
    return res[:top]

def cci_state(df: pd.DataFrame, cci: pd.Series, lookback: int = 25) -> str:
    if len(df) < lookback + 5 or pd.isna(cci.iloc[-1]):
        return "мало данных"
    p, c = df["close"].iloc[-lookback:], cci.iloc[-lookback:]
    if p.iloc[-1] > p.iloc[0] and c.iloc[-1] < c.iloc[0] and c.iloc[-1] > 80:
        return "импульс роста слабеет (CCI ниже, чем 25 баров назад, при выросшей цене)"
    if p.iloc[-1] < p.iloc[0] and c.iloc[-1] > c.iloc[0] and c.iloc[-1] < -80:
        return "импульс падения слабеет (CCI выше, чем 25 баров назад, при упавшей цене)"
    if c.iloc[-1] > 140:
        return "сильная перекупленность CCI"
    if c.iloc[-1] < -140:
        return "сильная перепроданность CCI"
    return "явного ослабления импульса нет"

def cloud_state(emas: Dict[str, float], price: float) -> str:
    above = sum(1 for v in emas.values() if price > v)
    if above >= 3:
        return "цена выше большей части облака → приоритет лонг"
    if above <= 1:
        return "цена ниже большей части облака → приоритет шорт"
    return "цена внутри облака → зона баланса"


# ====================== ПЛАН (правила, а не настроение ИИ) ======================
def _plan_side(sign: int, entry: float, atr: float, sup: List[float], res: List[float]):
    """sign=+1 лонг (стоп под поддержкой, цели у сопротивлений), sign=-1 шорт (зеркально). Возвращает stop, t1, t2, R."""
    stops_src, targ_src = (sup, res) if sign == 1 else (res, sup)
    cand = []
    for lv in stops_src:
        st = lv - sign * 0.2 * atr
        if 0.8 * atr <= sign * (entry - st) <= 2.5 * atr:
            cand.append(st)
    stop = (max(cand) if sign == 1 else min(cand)) if cand else entry - sign * 1.5 * atr
    R = abs(entry - stop)
    far = [t for t in targ_src if sign * (t - entry) >= 1.0 * R]
    t1 = (min(far) if sign == 1 else max(far)) if far else entry + sign * 1.5 * R
    if sign * (t1 - entry) > 5 * atr:
        t1 = entry + sign * 1.5 * R
    far2 = [t for t in targ_src if sign * (t - t1) >= 0.5 * R]
    t2 = (min(far2) if sign == 1 else max(far2)) if far2 else entry + sign * 3.0 * R
    if sign * (t2 - entry) > 6 * atr or sign * (t2 - t1) < 0.5 * R:
        t2 = None
    return stop, t1, t2, R

def build_plan(price: float, atr: float, emas: Dict[str, float], cci_txt: str, piv: List[dict], zones: List[dict]) -> dict:
    """Вердикт по правилам системы: облако EMA задаёт направление, CCI предупреждает о откате/отскоке, уровни — из пивотов, EMA и зон."""
    above = sum(1 for v in emas.values() if price > v)
    bias = "long" if above >= 3 else ("short" if above <= 1 else "flat")
    bear = ("импульс роста слабеет" in cci_txt) or ("перекупленность" in cci_txt)
    bull = ("импульс падения слабеет" in cci_txt) or ("перепроданность" in cci_txt)
    gap = 0.3 * atr
    sup = sorted([p["price"] for p in piv if p["type"] == "low" and p["price"] < price - gap]
                 + [v for v in emas.values() if v < price - gap] + [z["price"] for z in zones if z["price"] < price - gap], reverse=True)
    res = sorted([p["price"] for p in piv if p["type"] == "high" and p["price"] > price + gap]
                 + [v for v in emas.values() if v > price + gap] + [z["price"] for z in zones if z["price"] > price + gap])
    plan = {"bias": bias, "above": above, "sup": sup[:3], "res": res[:3]}
    if bias == "flat":
        plan.update(action="FLAT", up=max(emas.values()), down=min(emas.values()))
    elif (bias == "long" and not bear) or (bias == "short" and not bull):
        sg = 1 if bias == "long" else -1
        stop, t1, t2, R = _plan_side(sg, price, atr, sup, res)
        plan.update(action="LONG" if sg == 1 else "SHORT", entry=price, stop=stop, t1=t1, t2=t2, R=R, horizon=10)
    else:
        sg = 1 if bias == "long" else -1                     # тренд есть, но индикатор предупреждает: ждём откат/отскок к уровню
        lv = [x for x in (sup if sg == 1 else res) if 0.5 * atr <= abs(price - x) <= 3.5 * atr]
        x = (max(lv) if sg == 1 else min(lv)) if lv else price - sg * 1.5 * atr
        stop, t1, t2, R = _plan_side(sg, x, atr, [v for v in sup if v < x - gap], [v for v in res if v > x + gap])
        plan.update(action="WAIT_LONG" if sg == 1 else "WAIT_SHORT", level=x, stop=stop, t1=t1, t2=t2, R=R)
    return plan

def format_plan(price: float, atr: float, plan: dict, entry_note: str = "по закрытию") -> str:
    pc = lambda v: f"{(v / price - 1) * 100:+.1f}%"
    a = plan["action"]
    if a in ("LONG", "SHORT"):
        r1 = abs(plan["t1"] - price) / plan["R"]
        lines = [f"Вход: ~{price:.2f} ({entry_note})", f"Стоп: ~{plan['stop']:.2f} ({pc(plan['stop'])})",
                 f"Цель 1: ~{plan['t1']:.2f} ({pc(plan['t1'])}, {r1:.1f}R)"]
        if plan.get("t2"):
            lines.append(f"Цель 2: ~{plan['t2']:.2f} ({pc(plan['t2'])}, {abs(plan['t2'] - price) / plan['R']:.1f}R)")
        lines.append(f"Срок: до {plan['horizon']} торговых дней. Идея отменяется при касании стопа.")
        return "\n".join(lines)
    if a in ("WAIT_LONG", "WAIT_SHORT"):
        word = "отката вниз" if a == "WAIT_LONG" else "отскока вверх"
        side = "лонг" if a == "WAIT_LONG" else "шорт"
        t2 = f", цель 2 ~{plan['t2']:.2f}" if plan.get("t2") else ""
        return (f"Не догонять. Ждать {word} к ~{plan['level']:.2f} ({pc(plan['level'])} от цены).\n"
                f"Если там остановится и развернётся — рассматривать {side}: стоп ~{plan['stop']:.2f}, цель 1 ~{plan['t1']:.2f}{t2}.\n"
                f"Если цена пройдёт уровень без остановки — идея неактуальна.")
    return (f"Входа нет. Лонг рассматривать при закрытии выше ~{plan['up']:.2f} (верх облака), "
            f"шорт — ниже ~{plan['down']:.2f} (низ облака).")

CHART_VERDICTS = {"LONG": "ЛОНГ-идея", "SHORT": "ШОРТ-идея", "WAIT_LONG": "ЖДАТЬ ОТКАТ", "WAIT_SHORT": "ЖДАТЬ ОТСКОК", "FLAT": "БЕЗ ПЕРЕВЕСА"}
VERDICTS = {"LONG": "🟢 ЛОНГ-идея", "SHORT": "🔴 ШОРТ-идея (если торгуешь шорты)",
            "WAIT_LONG": "🟡 ЖДАТЬ ОТКАТ: тренд вверх, но CCI предупреждает",
            "WAIT_SHORT": "🟡 ЖДАТЬ ОТСКОК: тренд вниз, но CCI показывает перепроданность",
            "FLAT": "⚪ БЕЗ ПЕРЕВЕСА: цена внутри облака"}

# ====================== ИИ: Grok -> Gemini ======================
class AIError(Exception):
    pass

_breaker: Dict[str, Tuple[int, float]] = {}      # провайдер -> (число подряд ошибок, до какого времени пропускаем)

def _breaker_open(p: str) -> bool:
    return _breaker.get(p, (0, 0.0))[1] > time.time()

def _breaker_fail(p: str, hard: bool = False):
    n = _breaker.get(p, (0, 0.0))[0] + 1
    if hard or n >= 3:
        _breaker[p] = (n, time.time() + (1800 if hard else 600))
    else:
        _breaker[p] = (n, 0.0)

async def _grok(system: str, user: str) -> str:
    last = "нет моделей"
    for model in XAI_MODELS:
        for attempt in range(2):
            st, data, txt = await _http("POST", "https://api.x.ai/v1/chat/completions",
                                        headers={"Authorization": f"Bearer {XAI_API_KEY}"},
                                        json_body={"model": model, "temperature": 0.3, "max_tokens": 1300,
                                                   "messages": [{"role": "system", "content": system},
                                                                {"role": "user", "content": user}]}, timeout=60, proxy=AI_PROXY)
            if st == 200 and data:
                out = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
                if out:
                    return out.strip()
                last = f"{model}: пустой ответ"
                break
            last = f"{model}: HTTP {st}"
            if st in (401, 403):
                raise AIError(f"Grok: ключ не принят (HTTP {st})")
            if st in (402, 429):
                raise AIError(f"Grok: лимит/кредиты (HTTP {st})")
            if st in (400, 404):
                break                                  # нет такой модели — пробуем следующую
            if st >= 500 and attempt == 0:
                await asyncio.sleep(1.5)
                continue
            break
    raise AIError(f"Grok: {last}")

async def _gemini(system: str, user: str) -> str:
    last = "нет моделей"
    for model in GEMINI_MODELS:
        gen = {"temperature": 0.3, "maxOutputTokens": 1500}
        if "2.5-flash" in model:
            gen["thinkingConfig"] = {"thinkingBudget": 0}      # без «раздумий»: быстрее и не съедает лимит токенов
        st, data, txt = await _http("POST", f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                    headers={"x-goog-api-key": GEMINI_API_KEY},
                                    json_body={"systemInstruction": {"parts": [{"text": system}]},
                                               "contents": [{"role": "user", "parts": [{"text": user}]}],
                                               "generationConfig": gen}, timeout=60, proxy=AI_PROXY)
        if st == 200 and data:
            parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
            out = "".join(p.get("text", "") for p in parts).strip()
            if out:
                return out
            last = f"{model}: пустой ответ"
            continue
        last = f"{model}: HTTP {st}"
        if st == 429 or st == 404 or st >= 500:
            continue                                   # квота/нет модели/сбой — пробуем следующую модель
        raise AIError(f"Gemini: {last} {txt[:80]}")
    raise AIError(f"Gemini: {last}")

async def _groq(system: str, user: str) -> str:
    """Groq (GroqCloud, не xAI Grok): OpenAI-совместимый API, у бесплатного уровня лимиты по каждой модели отдельно."""
    last = "нет моделей"
    for model in GROQ_MODELS:
        body = {"model": model, "temperature": 0.3, "max_tokens": 1500,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if "gpt-oss" in model:
            body["reasoning_effort"] = "low"           # меньше «раздумий» — быстрее и не съедает лимит токенов
        for attempt in range(2):
            st, data, txt = await _http("POST", "https://api.groq.com/openai/v1/chat/completions",
                                        headers={"Authorization": f"Bearer {GROQ_API_KEY}"}, json_body=body, timeout=60, proxy=AI_PROXY)
            if st == 200 and data:
                out = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
                if out:
                    return out.strip()
                last = f"{model}: пустой ответ"
                break
            last = f"{model}: HTTP {st}"
            if st == 401:
                raise AIError("Groq: ключ не принят (HTTP 401)")
            if st == 403:
                raise AIError("Groq: доступ запрещён (HTTP 403) — возможна блокировка региона, задайте AI_PROXY")
            if st >= 500 and attempt == 0:
                await asyncio.sleep(1.5)
                continue
            break                                      # 400/404/413/429 — пробуем следующую модель (у каждой свой лимит)
    raise AIError(f"Groq: {last}")

async def _openrouter(system: str, user: str) -> str:
    last = "нет моделей"
    for model in OPENROUTER_MODELS:
        st, data, txt = await _http("POST", "https://openrouter.ai/api/v1/chat/completions",
                                    headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
                                    json_body={"model": model, "temperature": 0.3, "max_tokens": 1300,
                                               "messages": [{"role": "system", "content": system},
                                                            {"role": "user", "content": user}]}, timeout=60, proxy=AI_PROXY)
        if st == 200 and data:
            out = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
            if out:
                return out.strip()
            last = f"{model}: пустой ответ"
            continue
        last = f"{model}: HTTP {st}"
        if st in (401, 403):
            raise AIError(f"OpenRouter: ключ не принят (HTTP {st})")
        if st == 402:
            raise AIError(f"OpenRouter: лимит/кредиты (HTTP {st})")
        continue                                       # 400/404/429/5xx — пробуем следующую модель
    raise AIError(f"OpenRouter: {last}")

async def ai_complete(system: str, user: str) -> Tuple[str, str]:
    errors = []
    for prov in AI_ORDER:
        if prov == "grok" and not XAI_API_KEY:
            continue
        if prov == "groq" and not GROQ_API_KEY:
            continue
        if prov == "gemini" and not GEMINI_API_KEY:
            continue
        if prov == "openrouter" and not OPENROUTER_API_KEY:
            continue
        if prov not in ("grok", "groq", "gemini", "openrouter") or _breaker_open(prov):
            continue
        try:
            text = await {"grok": _grok, "groq": _groq, "gemini": _gemini, "openrouter": _openrouter}[prov](system, user)
            _breaker[prov] = (0, 0.0)
            return text, prov
        except AIError as e:
            errors.append(str(e))
            _breaker_fail(prov, hard=any(k in str(e) for k in ("ключ не принят", "лимит/кредиты", "доступ запрещён")))
        except Exception as e:
            errors.append(f"{prov}: {type(e).__name__}")
            _breaker_fail(prov)
    raise AIError("; ".join(errors) or "нет доступных ИИ-провайдеров (не заданы ключи)")

# ====================== ПРОГНОЗ: разбор и проверка ======================
def score_forecast(rec: dict, bars: List[dict], today: str) -> Optional[dict]:
    """Проверка по дневным барам строго ПОСЛЕ дня прогноза и до сегодняшнего (незавершённый бар не берём).
    Консервативно: если за один бар задеты и отмена, и цель, засчитываем отмену."""
    p, inv, t1, t2 = rec["price"], rec["inv"], rec["t1"], rec.get("t2")
    risk = abs(p - inv)
    if risk <= 0:
        return None
    sg = 1 if rec["dir"] == "long" else -1
    by_close = rec.get("method") == "global"        # «глобальный» метод обещает отмену по ЗАКРЕПЛЕНИЮ, а не по касанию
    n = 0
    for b in bars:
        if b["date"] <= rec["date"] or b["date"] >= today:
            continue
        n += 1
        if by_close:
            stop = b["c"] <= inv if sg == 1 else b["c"] >= inv
            if stop:                                 # выход по закрытию бара — может быть хуже -1R
                return {"status": "stop", "R": round(sg * (b["c"] - p) / risk, 2), "bars": n, "closed": b["date"]}
        else:
            stop = b["l"] <= inv if sg == 1 else b["h"] >= inv
            if stop:
                return {"status": "stop", "R": -1.0, "bars": n, "closed": b["date"]}
        h1 = b["h"] >= t1 if sg == 1 else b["l"] <= t1
        if h1:
            h2 = t2 is not None and ((b["h"] >= t2) if sg == 1 else (b["l"] <= t2))
            tgt = t2 if h2 else t1
            return {"status": "t2" if h2 else "t1", "R": round(sg * (tgt - p) / risk, 2), "bars": n, "closed": b["date"]}
        if n >= rec["horizon"]:
            return {"status": "expired", "R": round(sg * (b["c"] - p) / risk, 2), "bars": n, "closed": b["date"]}
    return None

# ====================== ЖУРНАЛ ======================
class Store:
    def __init__(self, path: Optional[str] = None):
        path = path or os.getenv("JOURNAL_PATH") or ("/data/journal.json" if os.path.isdir("/data") else "journal.json")
        self.path, self.lock, self.redis, self.key = path, asyncio.Lock(), None, "gann:journal"
        if REDIS_URL:
            try:
                import redis.asyncio as aioredis
                self.redis = aioredis.from_url(REDIS_URL, decode_responses=True)
            except Exception as e:
                logger.warning(f"Redis недоступен, журнал в файле: {e}")

    async def load(self) -> List[dict]:
        try:
            if self.redis:
                raw = await self.redis.get(self.key)
                return json.loads(raw) if raw else []
            if os.path.exists(self.path):
                try:
                    with open(self.path, encoding="utf-8") as f:
                        return json.load(f)
                except ValueError:                          # битый JSON: сохраняем копию и не затираем молча
                    bad = f"{self.path}.corrupt-{int(time.time())}"
                    os.replace(self.path, bad)
                    logger.error(f"journal: файл повреждён, сохранён как {bad}")
        except Exception as e:
            logger.error(f"journal load: {e}")
        return []

    async def save(self, items: List[dict]):
        items = items[-1500:]
        try:
            if self.redis:
                await self.redis.set(self.key, json.dumps(items, ensure_ascii=False))
            else:
                d = os.path.dirname(self.path)
                if d:
                    os.makedirs(d, exist_ok=True)
                tmp = self.path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:       # запись во временный файл + атомарная замена
                    json.dump(items, f, ensure_ascii=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
        except Exception as e:
            logger.error(f"journal save: {e}")

store = Store()

async def journal_add(rec: dict) -> Tuple[dict, bool]:
    """Пишет прогноз в журнал. Повтор того же (бар, тикер, направление, метод) не пишется: возвращает (существующая запись, False)."""
    async with store.lock:
        items = await store.load()
        for r in items:
            if (r.get("date"), r.get("ticker"), r.get("dir"), r.get("method")) == (rec.get("date"), rec["ticker"], rec["dir"], rec.get("method")):
                return r, False
        items.append(rec)
        await store.save(items)
        return rec, True

async def journal_update_once():
    async with store.lock:
        items = await store.load()
        open_recs = [r for r in items if r.get("status") == "open"]
        if not open_recs:
            return 0
        today = datetime.now(MSK).strftime("%Y-%m-%d")
        changed = 0
        for tk in sorted({r["ticker"] for r in open_recs}):
            oldest = min(r["date"] for r in open_recs if r["ticker"] == tk)
            age = (datetime.now(MSK).date() - datetime.strptime(oldest, "%Y-%m-%d").date()).days
            df = await moex_daily(tk, days=max(120, age + 20))      # окно должно покрывать самую старую открытую запись
            if df is None:
                continue
            bars = [{"date": t.strftime("%Y-%m-%d"), "o": o, "h": h, "l": l, "c": c}
                    for t, o, h, l, c in zip(df["time"], df["open"], df["high"], df["low"], df["close"])]
            for r in open_recs:
                if r["ticker"] != tk:
                    continue
                res = score_forecast(r, bars, today)
                if res:
                    r.update(res)
                    r["status"] = res["status"]
                    changed += 1
        if changed:
            await store.save(items)
        return changed

async def journal_loop():
    await asyncio.sleep(20)                       # первая проверка сразу после старта, дальше раз в 6 часов
    while True:
        try:
            n = await journal_update_once()
            logger.info(f"journal: закрыто прогнозов {n}")
        except Exception as e:
            logger.error(f"journal loop: {e}")
        await asyncio.sleep(6 * 3600)

def stats_text(items: List[dict]) -> str:
    closed = [r for r in items if r.get("status") not in (None, "open")]
    open_n = sum(1 for r in items if r.get("status") == "open")
    if not closed:
        return f"📒 Журнал: проверенных прогнозов пока нет (открытых: {open_n}). Проверка идёт автоматически по дневным барам."
    n = len(closed)
    cnt = {k: sum(1 for r in closed if r["status"] == k) for k in ("t2", "t1", "stop", "expired")}
    rs = [r["R"] for r in closed]
    net = []
    for r in closed:
        risk = abs(r["price"] - r["inv"])
        net.append(r["R"] - (COST_PCT / 100 * r["price"]) / risk if risk > 0 else r["R"])
    hit = (cnt["t1"] + cnt["t2"]) / n * 100
    lines = [f"📒 Журнал прогнозов: проверено {n}, открытых {open_n}",
             f"Цель достигнута: {cnt['t1'] + cnt['t2']} ({hit:.0f}%), отмена: {cnt['stop']}, срок вышел: {cnt['expired']}",
             f"Средний результат: {np.mean(rs):+.2f} R, после издержек ({COST_PCT}%): {np.mean(net):+.2f} R"]
    meths = {}
    for r in closed:
        meths.setdefault(r.get("method", "дневной"), []).append(r)
    if len(meths) > 1:
        for m, rs_ in meths.items():
            h = sum(1 for r in rs_ if r["status"] in ("t1", "t2")) / len(rs_) * 100
            lines.append(f"  · {m}: {len(rs_)} шт., цель {h:.0f}%, средн. {np.mean([r['R'] for r in rs_]):+.2f} R")
    lines.append("⚠️ Мало данных: до 30 прогнозов выводы ненадёжны." if n < 30 else "Нужны 100+ прогнозов и устойчивый плюс после издержек.")
    return "\n".join(lines)


# ====================== ГРАФИК ======================
def render_chart(ticker: str, df: pd.DataFrame, ctx: dict, plan: dict, verdict: str, bars: int = 170) -> Optional[bytes]:
    """PNG: свечи, облако EMA, веер Ганна и зоны схождения, пивоты, уровни плана, CCI. При любой ошибке — None (бот пришлёт только текст)."""
    try:
        import io
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(df)
        lo = max(0, n - bars)
        d = df.iloc[lo:].reset_index(drop=True)
        x = np.arange(len(d))
        price, atr = ctx["price"], ctx["atr"]
        # диапазон по цене: свечи + уровни плана
        levels = [plan.get(k) for k in ("stop", "t1", "t2", "level", "up", "down") if plan.get(k)]
        ymin = min([float(d["low"].min())] + [v for v in levels if v > 0]) * 0.985
        ymax = max([float(d["high"].max())] + levels) * 1.015
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9.5, 7.6), gridspec_kw={"height_ratios": [3.4, 1]}, sharex=True)
        fig.patch.set_facecolor("white")
        up = (d["close"] >= d["open"]).values
        ax.vlines(x, d["low"], d["high"], colors=np.where(up, "#2e7d32", "#c62828"), linewidth=0.8, zorder=3)
        ax.bar(x, (d["close"] - d["open"]).abs().clip(lower=price * 1e-5), bottom=np.minimum(d["open"], d["close"]),
               color=np.where(up, "#2e7d32", "#c62828"), width=0.62, zorder=3)
        # облако EMA
        ema = {k: calc_ema(df["close"], k).iloc[lo:].reset_index(drop=True) for k in (20, 50, 100, 200)}
        for k, col in ((20, "#1565c0"), (50, "#6a1b9a"), (100, "#ef6c00"), (200, "#455a64")):
            ax.plot(x, ema[k], color=col, linewidth=1.1, label=f"EMA{k}", zorder=2)
        ax.fill_between(x, ema[20], ema[50], where=(ema[20] >= ema[50]), color="#2e7d32", alpha=0.10, zorder=1)
        ax.fill_between(x, ema[20], ema[50], where=(ema[20] < ema[50]), color="#c62828", alpha=0.10, zorder=1)
        # зоны схождения
        for z in ctx.get("zones", []):
            ax.axhspan(z["price"] - 0.15 * atr, z["price"] + 0.15 * atr, color="#fbc02d", alpha=0.30, zorder=1)
            ax.text(1, z["price"], f"зона ×{z['strength']}", fontsize=7, color="#8d6e00", va="bottom")
        # веер Ганна: только линии рядом с ценой (иначе график превращается в паутину)
        near = sorted((l for l in ctx.get("lines", []) if abs(l["pp"] + l["slope"] * (n - 1 - l["pivot"]) - price) <= 4 * atr),
                      key=lambda l: abs(l["pp"] + l["slope"] * (n - 1 - l["pivot"]) - price))[:10]
        for l in near:
            xi0 = max(0, l["pivot"] - lo)
            xe = len(d) - 1 + 12
            ys = lambda xi: l["pp"] + l["slope"] * (xi + lo - l["pivot"])
            ax.plot([xi0, xe], [ys(xi0), ys(xe)], color="#2e7d32" if l["from"] == "low" else "#c62828", linewidth=0.8,
                    linestyle=(0, (2, 2)), alpha=0.6, zorder=2)
        # пивоты
        for p in ctx.get("piv", []):
            if p["idx"] >= lo:
                ax.scatter(p["idx"] - lo, p["price"], marker="v" if p["type"] == "high" else "^", s=26,
                           color="#c62828" if p["type"] == "high" else "#2e7d32", zorder=4, edgecolors="white", linewidths=0.4)
        # уровни плана
        def hl(val, text, col, ls="--"):
            ax.axhline(val, color=col, linestyle=ls, linewidth=1.2, zorder=2)
            ax.text(len(d) + 13.2, val, f"{text} {val:.2f}", fontsize=7.5, color=col, va="center", fontweight="bold")
        a = plan["action"]
        if a in ("LONG", "SHORT"):
            hl(price, "вход", "#1565c0"); hl(plan["stop"], "стоп", "#c62828"); hl(plan["t1"], "цель 1", "#2e7d32")
            if plan.get("t2"):
                hl(plan["t2"], "цель 2", "#2e7d32")
        elif a in ("WAIT_LONG", "WAIT_SHORT"):
            hl(plan["level"], "ждать у", "#ef6c00"); hl(plan["stop"], "стоп от него", "#c62828", ":"); hl(plan["t1"], "цель 1 от него", "#2e7d32", ":")
        else:
            hl(plan["up"], "лонг выше", "#2e7d32", ":"); hl(plan["down"], "шорт ниже", "#c62828", ":")
        ax.axhline(price, color="#1565c0", linewidth=0.6, alpha=0.5)
        ax.set_ylim(ymin, ymax)
        ax.set_xlim(-1, len(d) + 26)
        ax.legend(loc="upper left", fontsize=7, ncol=4, frameon=False)
        ax.set_title(f"{ticker}  {price:.2f} ₽  —  {verdict}", fontsize=11, loc="left", fontweight="bold")
        ax.grid(alpha=0.2)
        ax.yaxis.tick_left()
        # CCI
        cci = calc_cci(df, 20).iloc[lo:].reset_index(drop=True)
        ax2.plot(x, cci, color="#1565c0", linewidth=1.0)
        ax2.axhline(100, color="#999999", linewidth=0.7); ax2.axhline(-100, color="#999999", linewidth=0.7); ax2.axhline(0, color="#cccccc", linewidth=0.6)
        ax2.fill_between(x, cci, 100, where=(cci > 100), color="#c62828", alpha=0.25)
        ax2.fill_between(x, cci, -100, where=(cci < -100), color="#2e7d32", alpha=0.25)
        ax2.set_ylabel("CCI(20)", fontsize=8); ax2.grid(alpha=0.2)
        ticks = np.linspace(0, len(d) - 1, 8).astype(int)
        ax2.set_xticks(ticks); ax2.set_xticklabels([d["time"].iloc[i].strftime("%d.%m.%y") for i in ticks], fontsize=7)
        fig.text(0.01, 0.005, f"Пунктир — ближайшие линии веера Ганна (1x1 = {GANN_UNIT_ATR} ATR/бар); жёлтое — зона схождения 4+ линий. Не инвестсовет.", fontsize=6.5, color="#666666")
        fig.tight_layout(rect=(0, 0.015, 1, 1))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=105)
        plt.close(fig)
        return buf.getvalue()
    except Exception as e:
        logger.error(f"chart: {e}")
        return None

# ====================== АНАЛИЗ ======================
SYSTEM_PROMPT = """Ты — Товарищ Ганн, говоришь простым русским языком.
Тебе дан ГОТОВЫЙ план (вердикт, вход, стоп, цели) и данные расчёта.
Задача: 3–5 коротких предложений — почему такой вердикт (по данным), главный риск, что отменит идею.
Правила: не меняй и не придумывай числа и уровни, не предлагай других целей; если идея слабая или данные противоречат — скажи прямо;
не обещай результат; веер Ганна не имеет доказанной силы — опирайся на него только если есть зона схождения.
Без заголовков и списков, до 600 символов."""

def build_facts(ticker: str, df: pd.DataFrame, df4h: Optional[pd.DataFrame]) -> Tuple[str, dict]:
    price = float(df["close"].iloc[-1])
    atr = float(calc_atr(df, 20).iloc[-1])
    emas = {f"EMA{n}": float(calc_ema(df["close"], n).iloc[-1]) for n in (20, 50, 100, 200)}
    cci = calc_cci(df, 20)
    piv = find_pivots(df)
    unit = calc_atr(df, 20) * GANN_UNIT_ATR              # шкала веера фиксируется на баре пивота
    lines = fan_lines(df, piv, unit)
    zones = confluence_zones(lines, price, atr)
    highs = [p for p in piv if p["type"] == "high"][-3:]
    lows = [p for p in piv if p["type"] == "low"][-3:]
    refs = [f"цена ±1/2/3 ATR: {price - atr:.2f} / {price - 2 * atr:.2f} / {price - 3 * atr:.2f} | {price + atr:.2f} / {price + 2 * atr:.2f} / {price + 3 * atr:.2f}"]
    refs += [f"пивот-{p['type']} {p['price']:.2f} ({p['time'].strftime('%d.%m.%Y')})" for p in highs + lows]
    refs += [f"{k}={v:.2f}" for k, v in emas.items()]
    h4 = "4H: данные недоступны"
    if df4h is not None and len(df4h) > 30:
        p4, e4 = float(df4h["close"].iloc[-1]), float(calc_ema(df4h["close"], 50).iloc[-1])
        h4 = f"4H: цена {p4:.2f}, EMA50(4H) {e4:.2f} ({'выше' if p4 > e4 else 'ниже'})"
    ztxt = "\n".join(f"- {z['price']:.2f} (линий от разных пивотов: {z['strength']}; {', '.join(z['lines'])})" for z in zones) or "значимых зон схождения рядом нет (так бывает в ~3 днях из 4)"
    facts = (f"Тикер: {ticker}\nЦена (D): {price:.2f}\nATR(20): {atr:.2f} ({atr / price * 100:.2f}%)\n"
             f"Облако: {', '.join(f'{k}={v:.2f}' for k, v in emas.items())} → {cloud_state(emas, price)}\n"
             f"CCI(20): {cci.iloc[-1]:.1f} → {cci_state(df, cci)}\n{h4}\n\n"
             f"Зоны схождения веера (шкала: 1x1 = {GANN_UNIT_ATR} ATR за бар):\n{ztxt}\n\nОриентиры для целей/отмены:\n" + "\n".join(refs))
    return facts, {"price": price, "atr": atr, "emas": emas, "zones": zones, "piv": piv, "cci_txt": cci_state(df, cci),
                   "cci_val": float(cci.iloc[-1]), "h4": h4, "zones_txt": ztxt, "lines": lines}

def fallback_text(ticker: str, facts: str, why: str) -> str:
    return f"#{ticker}\nИИ сейчас недоступен ({why}). Данные расчёта:\n\n{facts}"

FOOTER = "\n\nℹ️ Не инвестсовет. Углы Ганна не имеют подтверждённой прогностической силы; точность прогнозов бота копится в /stats."

async def analyze_ticker(raw: str, user_id: int) -> Tuple[str, Optional[bytes]]:
    ticker = TICKER_ALIAS.get(raw.upper().strip(), raw.upper().strip())
    if not re.fullmatch(r"[A-Z0-9]{2,6}", ticker):
        return "Нужен тикер российской акции, например: SBER", None
    df_all = await moex_daily(ticker)
    if df_all is None or len(df_all) == 0:
        return f"❌ Нет данных по {ticker} на MOEX. Проверьте тикер (подробности — в логах бота).", None
    df, live = completed_bars(df_all)                     # сигнал — только по завершённым барам
    if len(df) < MIN_DAILY_BARS:
        return (f"❌ По {ticker} слишком короткая история: {len(df)} завершённых дневных баров, нужно не меньше {MIN_DAILY_BARS} "
                f"(иначе EMA200 и облако считаются неверно)."), None
    bar_date = df["time"].iloc[-1].strftime("%Y-%m-%d")
    bar_label = df["time"].iloc[-1].strftime("%d.%m")
    df4h = await ti_4h(ticker)
    facts, ctx = build_facts(ticker, df, df4h)
    price, atr = ctx["price"], ctx["atr"]
    plan = build_plan(price, atr, ctx["emas"], ctx["cci_txt"], ctx["piv"], ctx["zones"])
    pc = lambda v: f"{(v / price - 1) * 100:+.1f}%"
    e = ctx["emas"]
    zlines = ctx["zones_txt"].replace("\n", "; ") if ctx["zones"] else "значимых зон схождения нет"
    levels = ""
    if plan["sup"] or plan["res"]:
        levels = ("\nУровни: поддержки " + (" / ".join(f"{x:.2f}" for x in plan["sup"]) or "—") +
                  " · сопротивления " + (" / ".join(f"{x:.2f}" for x in plan["res"]) or "—"))
    live_txt = f" · сейчас {live:.2f} (день не закончен)" if live is not None and abs(live - price) > 1e-9 else ""
    head = (f"📊 {ticker}: {price:.2f} ₽ (закрытие {bar_label}){live_txt} · ATR {atr / price * 100:.1f}% в день\n{VERDICTS[plan['action']]}\n\n"
            f"Тренд: выше {plan['above']} из 4 EMA (20/50/100/200: {e['EMA20']:.2f} / {e['EMA50']:.2f} / {e['EMA100']:.2f} / {e['EMA200']:.2f})\n"
            f"CCI: {ctx['cci_val']:.0f} → {ctx['cci_txt']}\n{ctx['h4']}\nВеер Ганна: {zlines}{levels}")
    plan_txt = format_plan(price, atr, plan, entry_note=f"закрытие {bar_label}")
    body = f"{head}\n\nПЛАН\n{plan_txt}"
    comment, prov = "", "—"
    try:
        comment, prov = await ai_complete(SYSTEM_PROMPT, f"{facts}\n\nГОТОВЫЙ ПЛАН (вердикт: {VERDICTS[plan['action']]}):\n{plan_txt}")
        comment = comment.strip()[:700]
    except AIError as ex:
        logger.error(f"AI: {ex}")
    if comment:
        body += f"\n\n💬 {comment}"
    else:
        body += "\n\n💬 Комментарий ИИ сейчас недоступен — план рассчитан по правилам."
    if plan["action"] in ("LONG", "SHORT"):
        rec = {"id": uuid.uuid4().hex[:6], "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "date": bar_date, "ticker": ticker, "user": user_id, "price": price, "atr": atr,
               "provider": "rules", "status": "open", "dir": "long" if plan["action"] == "LONG" else "short",
               "t1": plan["t1"], "t2": plan.get("t2"), "inv": plan["stop"], "horizon": plan["horizon"]}
        saved, is_new = await journal_add(rec)
        if is_new:
            body += f"\n\n📒 Записано в журнал (#{saved['id']}), проверка через ≤{plan['horizon']} торг. дн. Итоги: /stats"
        else:
            body += f"\n\n📒 Этот сигнал по бару {bar_label} уже в журнале (#{saved['id']}) — повторно не пишу, чтобы не раздувать статистику."
    else:
        body += "\n\n📒 В журнал не записано: это не входной сигнал."
    png = None
    try:
        png = await asyncio.get_running_loop().run_in_executor(None, _render_locked, render_chart, ticker, df, ctx, plan, CHART_VERDICTS[plan["action"]])
    except Exception as ex:
        logger.error(f"chart executor: {ex}")
    return f"{body}\n[ИИ: {prov}]{FOOTER}", png


# ====================== ГЛОБАЛЬНЫЙ ВЗГЛЯД (в логике канала «Товарищ Ганн») ======================
# Логика автора по его постам: нисходящий/восходящий канал + «глобальные» углы Ганна + «глобальные» скользящие.
# Когда цена после отскока упирается в место, где они СХОДЯТСЯ, — ждёт откат; отмена — закрепление за зоной.
GLOBAL_CHANNEL_WEEKS = 80
GLOBAL_HORIZON_DAYS = 40
FAN_RATIOS = [("1x4", 0.25), ("1x3", 1 / 3), ("1x2", 0.5), ("1x1", 1.0), ("2x1", 2.0), ("3x1", 3.0), ("4x1", 4.0)]

def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    d = df.set_index("time")
    w = d.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return w.dropna(subset=["close"]).reset_index()

def zigzag(hi: np.ndarray, lo: np.ndarray, pct: float) -> List[tuple]:
    """Крупные развороты: (тип, индекс, цена). Разворот = откат от экстремума не меньше pct. Последний (незавершённый) экстремум тоже включён."""
    piv, mode, eh, el = [], None, 0, 0
    for i in range(len(hi)):
        if hi[i] > hi[eh]:
            eh = i
        if lo[i] < lo[el]:
            el = i
        if mode in (None, "down") and el < i and hi[i] >= lo[el] * (1 + pct):
            piv.append(("low", el, float(lo[el]))); mode, eh = "up", i
        elif mode in (None, "up") and eh < i and lo[i] <= hi[eh] * (1 - pct):
            piv.append(("high", eh, float(hi[eh]))); mode, el = "down", i
    if mode == "up":
        piv.append(("high", eh, float(hi[eh])))
    elif mode == "down":
        piv.append(("low", el, float(lo[el])))
    return piv

def tv_fan(i1: int, p1: float, i2: int, p2: float, last: int, label: str) -> List[dict]:
    """Веер как в TradingView: первая точка — начало лучей, линия 1x1 проходит через вторую точку."""
    if i2 == i1:
        return []
    slope = (p2 - p1) / (i2 - i1)
    return [{"name": f"угол {nm} от {label}", "type": "fan", "price": p1 + r * slope * (last - i1), "x0": i1, "y0": p1, "slope": r * slope}
            for nm, r in FAN_RATIOS]

def global_view(df: pd.DataFrame) -> Optional[dict]:
    if df is None or len(df) < 300:
        return None
    w = to_weekly(df)
    n = len(w)
    if n < 70:
        return None
    last = n - 1
    price = float(df["close"].iloc[-1])
    atrw = float(calc_atr(w, 14).iloc[-1])
    if not (atrw > 0):
        return None
    # канал: наклон по регрессии, границы — параллельные линии через экстремумы
    W = min(GLOBAL_CHANNEL_WEEKS, n)
    seg = w.iloc[-W:]
    x = np.arange(W)
    slope, icpt = np.polyfit(x, seg["close"].values, 1)
    fit = icpt + slope * x
    up_off = float(np.max(seg["high"].values - fit)); dn_off = float(np.min(seg["low"].values - fit))
    mid_now = float(icpt + slope * (W - 1)); up_now, dn_now = mid_now + up_off, mid_now + dn_off
    pos = (price - dn_now) / (up_now - dn_now) if up_now > dn_now else 0.5
    slope_pct = float(slope / seg["close"].mean() * 100)
    trend = "down" if slope_pct <= -0.12 else ("up" if slope_pct >= 0.12 else "range")
    levels = [{"name": "верх канала", "type": "channel", "price": up_now}, {"name": "низ канала", "type": "channel", "price": dn_now}]
    e50 = float(calc_ema(w["close"], 50).iloc[-1])
    levels.append({"name": "EMA50 (нед.)", "type": "ma", "price": e50})
    e100 = float(calc_ema(w["close"], 100).iloc[-1]) if n >= 100 else None
    if e100:
        levels.append({"name": "EMA100 (нед.)", "type": "ma", "price": e100})
    e200d = float(calc_ema(df["close"], 200).iloc[-1]) if len(df) >= 250 else None
    if e200d:
        levels.append({"name": "EMA200 (дн.)", "type": "ma", "price": e200d})
    # глобальные углы: от главных экстремумов за ~2.5 года и от последней крупной волны
    Wf = min(130, n); sg = w.iloc[-Wf:]; off = n - Wf
    iH = off + int(np.argmax(sg["high"].values)); iL = off + int(np.argmin(sg["low"].values))
    H, L = float(w["high"].iloc[iH]), float(w["low"].iloc[iL])
    lab = lambda i: w["time"].iloc[i].strftime("%m.%y")
    fans, used = [], set()
    if iH < iL:
        fans += tv_fan(iH, H, iL, L, last, f"макс. {lab(iH)}"); used.add((iH, iL))
    elif iL < iH:
        fans += tv_fan(iL, L, iH, H, last, f"мин. {lab(iL)}"); used.add((iL, iH))
    pv = zigzag(w["high"].values, w["low"].values, max(0.10, 2.5 * atrw / price))
    if len(pv) >= 2:
        a, b = pv[-2], pv[-1]
        if abs(b[2] / a[2] - 1) >= 0.08 and (a[1], b[1]) not in used:
            fans += tv_fan(a[1], a[2], b[1], b[2], last, f"{'макс.' if a[0] == 'high' else 'мин.'} {lab(a[1])}")
    levels += fans
    # зоны схождения: разные ТИПЫ инструментов (канал / средняя / угол) рядом
    near = sorted((l for l in levels if abs(l["price"] - price) <= 4 * atrw), key=lambda l: l["price"])
    clusters, cur = [], []
    for l in near:
        if cur and l["price"] - cur[-1]["price"] > 0.5 * atrw:
            clusters.append(cur); cur = []
        cur.append(l)
    if cur:
        clusters.append(cur)
    zones = [{"price": float(np.mean([l["price"] for l in c])), "top": max(l["price"] for l in c), "bottom": min(l["price"] for l in c),
              "strength": len({l["type"] for l in c}), "names": [l["name"] for l in c][:5]} for c in clusters]
    strong = [z for z in zones if z["strength"] >= 2]
    ups = [z for z in strong if z["price"] > price - 0.3 * atrw]
    dns = [z for z in strong if z["price"] < price + 0.3 * atrw]
    zu = min(ups, key=lambda z: abs(z["price"] - price)) if ups else None
    zd = min(dns, key=lambda z: abs(z["price"] - price)) if dns else None
    gv = {"price": price, "atrw": atrw, "trend": trend, "slope_pct": slope_pct, "pos": pos, "up": up_now, "dn": dn_now, "mid": mid_now,
          "e50": e50, "e100": e100, "e200d": e200d, "zones": zones, "zu": zu, "zd": zd, "levels": levels, "w": w, "W": W,
          "chan": (float(slope), float(icpt), up_off, dn_off), "action": "NONE", "note": ""}
    if trend == "down" and zu and zu["bottom"] - price <= 1.5 * atrw:
        stop = zu["top"] + 0.5 * atrw; R = stop - price
        if R <= 0 or R > 4 * atrw:
            gv["note"] = "зона сопротивления рядом, но стоп получается слишком широким"
        else:
            c1 = [z["price"] for z in strong if price - z["price"] >= R]
            t1 = max(c1) if c1 else price - 1.5 * R
            t2 = dn_now if price - dn_now >= (price - t1) + 0.5 * R else price - 3 * R
            gv.update(action="SHORT", entry=price, stop=stop, t1=t1, t2=t2, R=R)
    elif trend == "up" and zd and price - zd["top"] <= 1.5 * atrw:
        stop = zd["bottom"] - 0.5 * atrw; R = price - stop
        if R <= 0 or R > 4 * atrw:
            gv["note"] = "зона поддержки рядом, но стоп получается слишком широким"
        else:
            c1 = [z["price"] for z in strong if z["price"] - price >= R]
            t1 = min(c1) if c1 else price + 1.5 * R
            t2 = up_now if up_now - price >= (t1 - price) + 0.5 * R else price + 3 * R
            gv.update(action="LONG", entry=price, stop=stop, t1=t1, t2=t2, R=R)
    return gv

GLOBAL_STYLE = """Ты ведёшь трейдерский канал в стиле «Товарищ Ганн»: разговорно, уверенно, коротко, как пост для подписчиков.
Тебе даны расчёты «глобального взгляда» (канал, глобальные средние, углы Ганна, зоны схождения) и готовый план.
Структура: «Картина» → «Техника подсказывает» → «Сценарий» → «Отмена». До 900 символов.
Правила: используй ТОЛЬКО числа из данных; не придумывай новости, политику, фундаментал и «слухи»; не меняй уровни плана;
если зон схождения рядом нет — честно скажи, что перевеса нет; не обещай результат."""

def format_global(ticker: str, gv: dict) -> str:
    p = gv["price"]
    pc = lambda v: f"{(v / p - 1) * 100:+.1f}%"
    tr = {"down": "нисходящий", "up": "восходящий", "range": "боковой"}[gv["trend"]]
    L = [f"🌐 ГЛОБАЛЬНЫЙ ВЗГЛЯД: {ticker}, цена {p:.2f}",
         f"Канал ({GLOBAL_CHANNEL_WEEKS} нед.): {tr}, наклон {gv['slope_pct']:+.2f}%/нед.; цена на {gv['pos'] * 100:.0f}% высоты канала "
         f"(низ {gv['dn']:.2f} · середина {gv['mid']:.2f} · верх {gv['up']:.2f})",
         "Глобальные средние: EMA50(нед.) {:.2f}".format(gv["e50"]) + (f" · EMA100(нед.) {gv['e100']:.2f}" if gv["e100"] else "") +
         (f" · EMA200(дн.) {gv['e200d']:.2f}" if gv["e200d"] else "")]
    zu, zd = gv["zu"], gv["zd"]
    L.append("Зона схождения выше: " + (f"~{zu['price']:.2f} ({pc(zu['price'])}; {', '.join(zu['names'])})" if zu else "нет"))
    L.append("Зона схождения ниже: " + (f"~{zd['price']:.2f} ({pc(zd['price'])}; {', '.join(zd['names'])})" if zd else "нет"))
    a = gv["action"]
    if a == "SHORT":
        L += ["", "СЦЕНАРИЙ: отскок в нисходящем тренде упёрся в зону сопротивления — приоритет отката вниз (локально рост до зоны возможен).",
              f"Вход ~{gv['entry']:.2f} · Стоп ~{gv['stop']:.2f} ({pc(gv['stop'])}) · Цель 1 ~{gv['t1']:.2f} ({pc(gv['t1'])}) · Цель 2 ~{gv['t2']:.2f} ({pc(gv['t2'])})",
              f"Срок: ~{GLOBAL_HORIZON_DAYS // 5} недель. Отмена — закрепление выше ~{gv['stop']:.2f}."]
    elif a == "LONG":
        L += ["", "СЦЕНАРИЙ: откат в восходящем тренде дошёл до зоны поддержки — приоритет продолжения роста.",
              f"Вход ~{gv['entry']:.2f} · Стоп ~{gv['stop']:.2f} ({pc(gv['stop'])}) · Цель 1 ~{gv['t1']:.2f} ({pc(gv['t1'])}) · Цель 2 ~{gv['t2']:.2f} ({pc(gv['t2'])})",
              f"Срок: ~{GLOBAL_HORIZON_DAYS // 5} недель. Отмена — закрепление ниже ~{gv['stop']:.2f}."]
    else:
        L += ["", "СЦЕНАРИЙ: без перевеса." + (f" {gv['note']}." if gv["note"] else " Цена не у зоны схождения канала, углов и средних, либо тренд боковой.")]
    return "\n".join(L)

def render_global_chart(ticker: str, gv: dict, weeks: int = 120) -> Optional[bytes]:
    try:
        import io
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        w = gv["w"]; n = len(w); lo = max(0, n - weeks); d = w.iloc[lo:].reset_index(drop=True); x = np.arange(len(d))
        price, atrw = gv["price"], gv["atrw"]
        lv = [gv.get(k) for k in ("stop", "t1", "t2") if gv.get(k)]
        ymin = min([float(d["low"].min())] + lv) * 0.97; ymax = max([float(d["high"].max())] + lv) * 1.03
        fig, ax = plt.subplots(figsize=(9.5, 6.4))
        up = (d["close"] >= d["open"]).values
        ax.vlines(x, d["low"], d["high"], colors=np.where(up, "#2e7d32", "#c62828"), linewidth=0.9, zorder=3)
        ax.bar(x, (d["close"] - d["open"]).abs().clip(lower=price * 1e-5), bottom=np.minimum(d["open"], d["close"]),
               color=np.where(up, "#2e7d32", "#c62828"), width=0.6, zorder=3)
        slope, icpt, uo, do = gv["chan"]; W = gv["W"]; xs0 = n - W
        xx = np.array([max(xs0, lo) - lo, len(d) - 1 + 14])
        for off, col, ls in ((uo, "#1565c0", "-"), (do, "#1565c0", "-"), (0.5 * (uo + do), "#1565c0", ":")):
            ax.plot(xx, icpt + slope * ((xx + lo) - xs0) + off, color=col, linestyle=ls, linewidth=1.3, alpha=0.8, zorder=2)
        ax.fill_between(xx, icpt + slope * ((xx + lo) - xs0) + do, icpt + slope * ((xx + lo) - xs0) + uo, color="#1565c0", alpha=0.06, zorder=1)
        for k, col in ((50, "#6a1b9a"), (100, "#ef6c00")):
            if n >= k:
                ax.plot(x, calc_ema(w["close"], k).iloc[lo:].values, color=col, linewidth=1.2, label=f"EMA{k} (нед.)", zorder=2)
        for l in gv["levels"]:
            if l["type"] == "fan" and abs(l["price"] - price) <= 4 * atrw:
                xe = len(d) - 1 + 14; xa = max(0, l["x0"] - lo)
                ax.plot([xa, xe], [l["y0"] + l["slope"] * (xa + lo - l["x0"]), l["y0"] + l["slope"] * (xe + lo - l["x0"])],
                        color="#888888", linewidth=0.8, linestyle=(0, (2, 2)), alpha=0.7, zorder=2)
        for z in gv["zones"]:
            if z["strength"] >= 2:
                ax.axhspan(z["bottom"] - 0.15 * atrw, z["top"] + 0.15 * atrw, color="#fbc02d", alpha=0.35, zorder=1)
        def hl(v, t, c):
            ax.axhline(v, color=c, linestyle="--", linewidth=1.1, zorder=2)
            ax.text(len(d) + 15, v, f"{t} {v:.2f}", fontsize=7.5, color=c, va="center", fontweight="bold")
        if gv["action"] in ("SHORT", "LONG"):
            hl(gv["entry"], "вход", "#1565c0"); hl(gv["stop"], "стоп", "#c62828"); hl(gv["t1"], "цель 1", "#2e7d32"); hl(gv["t2"], "цель 2", "#2e7d32")
        ax.set_ylim(ymin, ymax); ax.set_xlim(-1, len(d) + 28); ax.grid(alpha=0.2); ax.legend(loc="upper left", fontsize=7, frameon=False)
        ticks = np.linspace(0, len(d) - 1, 8).astype(int)
        ax.set_xticks(ticks); ax.set_xticklabels([d["time"].iloc[i].strftime("%m.%y") for i in ticks], fontsize=7)
        title = {"SHORT": "ШОРТ-сценарий", "LONG": "ЛОНГ-сценарий"}.get(gv["action"], "без перевеса")
        ax.set_title(f"{ticker}  {price:.2f} ₽  —  глобальный взгляд: {title}", fontsize=11, loc="left", fontweight="bold")
        fig.text(0.01, 0.005, "Недельный график: синий канал, EMA50/100, пунктир — углы Ганна (1x1 через вторую точку, как в TradingView), жёлтое — зона схождения. Не инвестсовет.", fontsize=6.3, color="#666666")
        fig.tight_layout(rect=(0, 0.015, 1, 1))
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=105); plt.close(fig)
        return buf.getvalue()
    except Exception as e:
        logger.error(f"global chart: {e}")
        return None

async def global_analyze(raw: str, user_id: int) -> Tuple[str, Optional[bytes]]:
    ticker = TICKER_ALIAS.get(raw.upper().strip(), raw.upper().strip())
    if not re.fullmatch(r"[A-Z0-9]{2,6}", ticker):
        return "Нужен тикер российской акции или IMOEX, например: /global IMOEX", None
    df_all = await moex_daily(ticker, days=1800)
    live = None
    df = None
    if df_all is not None and len(df_all):
        df, live = completed_bars(df_all)
    gv = global_view(df) if df is not None else None
    if gv is None:
        return f"❌ Недостаточно данных по {ticker} для глобального взгляда (нужно ~1.5+ года дневной истории).", None
    bar_date = df["time"].iloc[-1].strftime("%Y-%m-%d")
    body = format_global(ticker, gv)
    if live is not None and abs(live - gv["price"]) > 1e-9:
        body += f"\n(Расчёт по закрытию {df['time'].iloc[-1].strftime('%d.%m')}; сейчас {live:.2f}, день не закончен.)"
    comment, prov = "", "—"
    try:
        comment, prov = await ai_complete(GLOBAL_STYLE, body)
        comment = comment.strip()[:900]
    except AIError as ex:
        logger.error(f"AI: {ex}")
    body += f"\n\n💬 {comment}" if comment else "\n\n💬 Комментарий ИИ сейчас недоступен — сценарий рассчитан по правилам."
    if gv["action"] in ("SHORT", "LONG"):
        rec = {"id": uuid.uuid4().hex[:6], "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "date": bar_date, "ticker": ticker, "user": user_id, "price": gv["price"], "atr": gv["atrw"],
               "provider": "rules", "method": "global", "status": "open", "dir": "short" if gv["action"] == "SHORT" else "long",
               "t1": gv["t1"], "t2": gv["t2"], "inv": gv["stop"], "horizon": GLOBAL_HORIZON_DAYS}
        saved, is_new = await journal_add(rec)
        if is_new:
            body += f"\n\n📒 Записано в журнал (#{saved['id']}, метод «глобальный», срок ≤{GLOBAL_HORIZON_DAYS} торг. дней, отмена — по закрытию). Итоги: /stats"
        else:
            body += f"\n\n📒 Этот сигнал по бару {bar_date} уже в журнале (#{saved['id']}) — повторно не пишу."
    png = None
    try:
        png = await asyncio.get_running_loop().run_in_executor(None, _render_locked, render_global_chart, ticker, gv)
    except Exception as ex:
        logger.error(f"global chart executor: {ex}")
    return f"{body}\n[ИИ: {prov}]{FOOTER}", png

# ====================== БЭКТЕСТ: walk-forward + случайный вход с той же геометрией ======================
# Правила и проверка исхода — те же функции, что и в боте (build_plan / global_view / score_forecast), поэтому цифры сопоставимы с журналом.
# Нет заглядывания вперёд: на баре i используются только данные до i включительно (пивоты — только подтверждённые), unit веера — на баре пивота.
BACKTEST_TICKERS = [t.strip().upper() for t in os.getenv("BACKTEST_TICKERS", "SBER,GAZP,LKOH,ROSN,GMKN,NVTK,TATN,YDEX,MGNT,VTBR").split(",") if t.strip()]
BT_WARMUP = {"daily": MIN_DAILY_BARS, "global": 420}     # сколько баров истории нужно до первого сигнала
BT_STRIDE = {"daily": 1, "global": 5}                    # global считается тяжело: смотрим раз в неделю
BT_DRAWS = 20                                            # случайных входов на каждую реальную сделку

def _bt_bars(df: pd.DataFrame) -> List[dict]:
    return [{"date": t.strftime("%Y-%m-%d"), "o": o, "h": h, "l": l, "c": c}
            for t, o, h, l, c in zip(df["time"], df["open"], df["high"], df["low"], df["close"])]

def bt_signals(df: pd.DataFrame, method: str):
    """Идёт по истории бар за баром, фиксирует сигнал по закрытию бара и сразу проверяет его исход теми же правилами, что журнал.
    Сделки не пересекаются: следующий сигнал ищется после закрытия предыдущей."""
    n = len(df)
    atr_s, cci_s = calc_atr(df, 20), calc_cci(df, 20)
    emas = {k: calc_ema(df["close"], k) for k in (20, 50, 100, 200)}
    piv_all = find_pivots(df) if method == "daily" else []
    bars = _bt_bars(df)
    trades, i, stride = [], BT_WARMUP[method], BT_STRIDE[method]
    while i < n - 1:
        sig, atr = None, float(atr_s.iloc[i])
        try:
            if method == "daily" and atr > 0:
                sub = df.iloc[:i + 1]
                piv = [p for p in piv_all if p["idx"] + 5 <= i]          # пивот подтверждён только через 5 баров
                price = float(df["close"].iloc[i])
                e = {f"EMA{k}": float(emas[k].iloc[i]) for k in emas}
                lines = fan_lines(sub, piv, atr_s.iloc[:i + 1] * GANN_UNIT_ATR)
                zones = confluence_zones(lines, price, atr)
                plan = build_plan(price, atr, e, cci_state(sub, cci_s.iloc[:i + 1]), piv, zones)
                if plan["action"] in ("LONG", "SHORT"):
                    sig = {"dir": "long" if plan["action"] == "LONG" else "short", "price": price, "inv": plan["stop"],
                           "t1": plan["t1"], "t2": plan.get("t2"), "horizon": plan["horizon"]}
            elif method == "global":
                gv = global_view(df.iloc[:i + 1])
                if gv and gv["action"] in ("LONG", "SHORT"):
                    sig = {"dir": "long" if gv["action"] == "LONG" else "short", "price": gv["price"], "inv": gv["stop"],
                           "t1": gv["t1"], "t2": gv["t2"], "horizon": GLOBAL_HORIZON_DAYS, "method": "global"}
        except Exception as ex:
            logger.warning(f"backtest {method} bar {i}: {ex}")
        if sig is None:
            i += stride
            continue
        rec = dict(sig, date=bars[i]["date"], atr=atr)
        res = score_forecast(rec, bars, "9999-12-31")
        if res is None:                                                   # не успела закрыться до конца данных
            break
        trades.append({**rec, **res, "i": i})
        i += max(res["bars"], 1)
    return trades, atr_s, bars

def bt_baseline(trades: List[dict], atr_s: pd.Series, bars: List[dict], method: str, seed: int = 1) -> List[dict]:
    """Случайный вход: то же направление и та же геометрия стоп/цели (в ATR), но в случайный день истории."""
    rng = random.Random(seed)
    lo, hi = BT_WARMUP[method], len(bars) - 2
    out = []
    for t in trades:
        a, sg = t["atr"], (1 if t["dir"] == "long" else -1)
        g_r, g_1 = abs(t["price"] - t["inv"]) / a, abs(t["t1"] - t["price"]) / a
        g_2 = abs(t["t2"] - t["price"]) / a if t.get("t2") else None
        for _ in range(BT_DRAWS):
            k = rng.randint(lo, hi)
            ak, pk = float(atr_s.iloc[k]), bars[k]["c"]
            if not ak > 0:
                continue
            rec = {"dir": t["dir"], "price": pk, "inv": pk - sg * g_r * ak, "t1": pk + sg * g_1 * ak,
                   "t2": (pk + sg * g_2 * ak) if g_2 else None, "horizon": t["horizon"], "date": bars[k]["date"], "method": t.get("method")}
            res = score_forecast(rec, bars, "9999-12-31")
            if res:
                out.append({**rec, **res})
    return out

def _net_r(t: dict) -> float:
    risk = abs(t["price"] - t["inv"])
    return t["R"] - (COST_PCT / 100 * t["price"]) / risk if risk > 0 else t["R"]

def wilson(w: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)

def bt_summary(trades: List[dict]) -> dict:
    n = len(trades)
    net = [_net_r(t) for t in trades]
    gross = [t["R"] for t in trades]
    wins = sum(1 for t in trades if t["status"] in ("t1", "t2"))
    pos, neg = sum(x for x in net if x > 0), -sum(x for x in net if x < 0)
    cum = peak = dd = 0.0
    for x in (_net_r(t) for t in sorted(trades, key=lambda t: t["date"])):
        cum += x
        peak = max(peak, cum)
        dd = min(dd, cum - peak)
    sd = float(np.std(net, ddof=1)) if n > 1 else 0.0
    return {"n": n, "wins": wins, "hit": wins / n if n else 0.0, "ci": wilson(wins, n), "gross": float(np.mean(gross)) if n else 0.0,
            "net": float(np.mean(net)) if n else 0.0, "se": sd / math.sqrt(n) if n > 1 else 0.0,
            "pf": (pos / neg) if neg > 0 else float("inf"), "dd": dd,
            "stops": sum(1 for t in trades if t["status"] == "stop"), "exp": sum(1 for t in trades if t["status"] == "expired")}

def bt_run(sets: List[Tuple[str, pd.DataFrame]], method: str) -> str:
    """Синхронная тяжёлая часть (вызывается в executor)."""
    real, base, bh, years = [], [], [], []
    for tk, df in sets:
        tr, atr_s, bars = bt_signals(df, method)
        real += [dict(t, ticker=tk) for t in tr]
        base += bt_baseline(tr, atr_s, bars, method)
        w = BT_WARMUP[method]
        bh.append(float(df["close"].iloc[-1] / df["close"].iloc[w] - 1))
        years.append((len(df) - w) / 250)
    name = "дневной метод" if method == "daily" else "метод /global (отмена по закрытию)"
    head = f"🧪 Бэктест: {name}, {len(sets)} тикеров ({', '.join(t for t, _ in sets)}), в среднем {np.mean(years):.1f} г. после прогрева"
    S = bt_summary(real)
    if S["n"] == 0:
        return head + "\n\nСигналов за период не было."
    B = bt_summary(base) if base else None
    lo, hi = S["ci"]
    L = [head, "",
         f"Сделок: {S['n']} (лонг {sum(1 for t in real if t['dir'] == 'long')} / шорт {sum(1 for t in real if t['dir'] == 'short')}), не пересекаются",
         f"Цель достигнута: {S['hit'] * 100:.0f}% [95% ДИ {lo * 100:.0f}–{hi * 100:.0f}%] · отмена {S['stops']} · срок вышел {S['exp']}",
         f"Средний результат: {S['gross']:+.2f}R, после издержек ({COST_PCT}%): {S['net']:+.2f}R (±{S['se']:.2f})",
         f"Profit factor {S['pf']:.2f} · макс. просадка {S['dd']:.1f}R (по корзине подряд)"]
    z = None
    if B and B["n"]:
        z = (S["net"] - B["net"]) / S["se"] if S["se"] > 0 else 0.0
        L += [f"Случайный вход с той же геометрией ({B['n']} шт.): цель {B['hit'] * 100:.0f}%, после издержек {B['net']:+.2f}R",
              f"Разница с базой: {S['net'] - B['net']:+.2f}R (z = {z:.1f})"]
    L.append(f"Buy&hold за тот же период, в среднем по тикерам: {np.mean(bh) * 100:+.0f}%")
    if S["n"] < 30:
        verdict = "Вывод: сделок слишком мало, цифры — шум."
    elif S["net"] <= 0 or z is None or z < 2:
        verdict = "Вывод: преимущество над случайным входом НЕ подтверждено."
    else:
        verdict = "Вывод: есть признак преимущества над случайным входом (z ≥ 2) — проверьте на других тикерах и периодах."
    L += ["", verdict,
          "⚠️ Оговорки: тикеры — нынешние ликвидные (смещение выживших); пороги правил подбирались «на глаз» по тем же данным; "
          "гэпы, дивиденды, проскальзывание и ставка займа для шортов не учтены."]
    return "\n".join(L)

bt_lock = asyncio.Lock()

async def backtest(method: str, tickers: List[str]) -> str:
    sets, skipped = [], []
    for tk in tickers:
        df = await moex_daily(tk, days=1800)
        if df is None or len(df) == 0:
            skipped.append(tk)
            continue
        df, _ = completed_bars(df)
        if len(df) < BT_WARMUP[method] + 60:
            skipped.append(tk)
            continue
        sets.append((tk, df))
    if not sets:
        return "❌ Не набралось данных для бэктеста (нужно ~2+ года дневной истории по тикеру)."
    text = await asyncio.get_running_loop().run_in_executor(None, bt_run, sets, method)
    return text + (f"\nПропущены (нет данных/короткая история): {', '.join(skipped)}" if skipped else "")

_plot_lock = threading.Lock()                     # pyplot не потокобезопасен

def _render_locked(fn, *args):
    with _plot_lock:
        return fn(*args)

# ====================== ДОСТУП И ЛИМИТЫ ======================
class Limiter:
    def __init__(self):
        self.hits: Dict[int, List[float]] = {}
        self.day, self.day_n = "", 0

    def check(self, uid: int, admin: bool) -> Optional[str]:
        today = datetime.now(MSK).strftime("%Y-%m-%d")
        if today != self.day:
            self.day, self.day_n = today, 0
        if self.day_n >= DAILY_LIMIT:
            return "Дневной лимит бота исчерпан. Попробуйте завтра."
        now = time.time()
        h = [t for t in self.hits.get(uid, []) if now - t < 3600]
        if not admin and len(h) >= USER_LIMIT_PER_HOUR:
            return f"Лимит {USER_LIMIT_PER_HOUR} разборов в час. Подождите немного."
        h.append(now)
        self.hits[uid] = h
        self.day_n += 1
        return None

limiter = Limiter()
ai_sem = asyncio.Semaphore(2)

def is_allowed(uid: int) -> bool:
    return not ALLOWED_USER_IDS or uid in ALLOWED_USER_IDS

def is_admin(uid: int) -> bool:
    return uid in ADMIN_IDS

# ====================== HANDLERS ======================
dp = Dispatcher()

HELP = ("Кидай тикер российской акции (SBER, GAZP, LKOH, YDEX...).\n"
        "Разбор: веер Ганна + зоны схождения + CCI + облако EMA + 4H.\n\n"
        "/global IMOEX — глобальный взгляд (канал + углы Ганна + средние), можно и по акции\n/backtest [daily|global] [тикеры] — проверка правил на истории против случайного входа\n/stats — статистика точности прошлых прогнозов\n/journal — последние прогнозы\n/id — ваш Telegram ID")

@dp.message(Command("start", "help"))
async def h_start(message: types.Message):
    await message.answer(HELP)

@dp.message(Command("id"))
async def h_id(message: types.Message):
    await message.answer(f"Ваш Telegram ID: {message.from_user.id}\nДобавьте его в ALLOWED_USER_IDS.")

@dp.message(Command("stats"))
async def h_stats(message: types.Message):
    if not is_allowed(message.from_user.id):
        return await message.answer("Доступ закрыт.")
    await message.answer(stats_text(await store.load()))

@dp.message(Command("journal"))
async def h_journal(message: types.Message):
    if not is_allowed(message.from_user.id):
        return await message.answer("Доступ закрыт.")
    items = (await store.load())[-10:][::-1]
    if not items:
        return await message.answer("Журнал пуст.")
    out = []
    for r in items:
        res = f" → {r['status']} {r.get('R', '')}R" if r["status"] != "open" else " (открыт)"
        out.append(f"#{r['id']} {r['ticker']} {r['dir']} {r['price']:.2f} → {r['t1']:.2f} / стоп {r['inv']:.2f}{res}")
    await message.answer("\n".join(out))

@dp.message(Command("global"))
async def h_global(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_allowed(uid):
        return await message.answer(f"Доступ закрыт. Ваш ID: {uid}")
    parts = (message.text or "").split()
    if len(parts) < 2:
        return await message.answer("Формат: /global IMOEX или /global SBER")
    err = limiter.check(uid, is_admin(uid))
    if err:
        return await message.answer(err)
    msg = await message.answer(f"Считаю глобальный взгляд {parts[1].upper()}...")
    try:
        async with ai_sem:
            result, png = await global_analyze(parts[1], uid)
        if png:
            await message.answer_photo(types.BufferedInputFile(png, filename=f"{parts[1].upper()}_global.png"))
        await msg.edit_text(result[:4000])
    except Exception:
        logger.exception("global failed")
        await msg.edit_text("Не удалось сделать глобальный взгляд. Попробуйте позже.")

@dp.message(Command("backtest"))
async def h_backtest(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    if not is_allowed(uid):
        return await message.answer(f"Доступ закрыт. Ваш ID: {uid}")
    args = (message.text or "").split()[1:]
    method = "daily"
    if args and args[0].lower() in ("daily", "global"):
        method = args.pop(0).lower()
    tickers = [TICKER_ALIAS.get(a.upper(), a.upper()) for a in args][:12] or BACKTEST_TICKERS
    if not all(re.fullmatch(r"[A-Z0-9]{2,6}", t) for t in tickers):
        return await message.answer("Формат: /backtest [daily|global] [тикеры...], например: /backtest global SBER GAZP")
    if bt_lock.locked():
        return await message.answer("Бэктест уже идёт, подождите.")
    err = limiter.check(uid, is_admin(uid))
    if err:
        return await message.answer(err)
    msg = await message.answer(f"Считаю бэктест ({method}, {len(tickers)} тикеров)… это может занять до пары минут.")
    try:
        async with bt_lock:
            result = await backtest(method, tickers)
        await msg.edit_text(result[:4000])
    except Exception:
        logger.exception("backtest failed")
        await msg.edit_text("Не удалось посчитать бэктест. Подробности в логах.")

@dp.message(F.text)
async def h_ticker(message: types.Message):
    uid = message.from_user.id if message.from_user else 0
    text = (message.text or "").strip()
    if text.startswith("/"):
        return
    if not is_allowed(uid):
        return await message.answer(f"Доступ закрыт. Ваш ID: {uid}")
    if len(text) > 12 or " " in text:
        return await message.answer("Просто тикер, например: SBER")
    err = limiter.check(uid, is_admin(uid))
    if err:
        return await message.answer(err)
    msg = await message.answer(f"Считаю {text.upper()}...")
    try:
        async with ai_sem:
            result, png = await analyze_ticker(text, uid)
        if png:
            await message.answer_photo(types.BufferedInputFile(png, filename=f"{text.upper()}.png"))
        await msg.edit_text(result[:4000])
    except Exception:
        logger.exception("analyze failed")
        await msg.edit_text("Не удалось сделать разбор. Попробуйте позже.")

# ====================== WEBHOOK ======================
async def health(request):
    return web.json_response({"ok": True})

def run_mode() -> str:
    return "webhook" if WEBHOOK_URL else "polling"

def main():
    if not BOT_TOKEN:
        raise SystemExit("Не задан BOT_TOKEN")
    if not (GROQ_API_KEY or XAI_API_KEY or GEMINI_API_KEY or OPENROUTER_API_KEY):
        logger.warning("Нет ключей ИИ (GROQ_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY / XAI_API_KEY): бот будет отдавать только расчёт без текста.")
    if not ALLOWED_USER_IDS:
        logger.warning("ALLOWED_USER_IDS не задан: бот открыт всем (лимиты включены). Узнайте ID командой /id и задайте переменную.")
    logger.info(f"Режим: {run_mode()}; журнал: {store.path}")
    tg_proxy = os.getenv("TELEGRAM_PROXY")             # если с хостинга не открывается api.telegram.org
    if tg_proxy:
        from aiogram.client.session.aiohttp import AiohttpSession
        bot = Bot(token=BOT_TOKEN, session=AiohttpSession(proxy=tg_proxy))
    else:
        bot = Bot(token=BOT_TOKEN)
    tasks: List[asyncio.Task] = []

    if run_mode() == "polling":
        async def run():
            tasks.append(asyncio.create_task(journal_loop()))
            await bot.delete_webhook(drop_pending_updates=True)
            try:
                await dp.start_polling(bot)
            finally:
                for t in tasks:
                    t.cancel()
                await bot.session.close()
        asyncio.run(run())
        return

    if not os.getenv("WEBHOOK_SECRET"):
        logger.warning("WEBHOOK_SECRET не задан: использован случайный на время работы процесса.")

    async def on_startup(app):
        tasks.append(asyncio.create_task(journal_loop()))
        await bot.set_webhook(WEBHOOK_URL, secret_token=WEBHOOK_SECRET)
        logger.info(f"Webhook set → {WEBHOOK_URL}")

    async def on_shutdown(app):
        for t in tasks:
            t.cancel()
        await bot.delete_webhook()
        await bot.session.close()

    app = web.Application()
    app.router.add_get("/", health)
    app.router.add_get("/health", health)
    SimpleRequestHandler(dispatcher=dp, bot=bot, secret_token=WEBHOOK_SECRET).register(app, path=WEBHOOK_PATH)
    setup_application(app, dp, bot=bot)
    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    web.run_app(app, host="0.0.0.0", port=PORT)

if __name__ == "__main__":
    main()
