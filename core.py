"""
Crypto ML Lab v22 - Long/short signals, expected price movement and PAPER futures trading.
v22: PAPER tab = AUTO timeframe (model ranks every coin x timeframe by expected profit and picks the best),
     live price ticker, trade chart with entry/SL/TP/liquidation lines, CALCULATIONS and BRAIN (thought log)
     sections, breakeven + trailing stop with time-exit extension while a trade is in profit,
     per-timeframe results table and a circuit-breaker for losing timeframes.
v21: PAPER tab = simulated USDT-M futures account (leverage, taker/maker fees, slippage, funding, liquidation,
     daily-loss / drawdown halts), auto-trading the app's own signals on real 1-minute candles. No real orders.
v20: triple-barrier labels (same exit rules as the backtest), pooled 5-coin training, logistic + GBM ensemble,
     Platt calibration, one shared train/threshold pipeline for backtest and live prediction, embargo,
     taker-buy / BTC-lead / funding / multi-scale features, regime + cost + expected-value filters,
     block-bootstrap AUC interval, stricter PROMISING grade with a final 15% test, Brier score in HISTORY.
v19: SENTIMENT tab = live crypto news/social feed with per-coin bullish/bearish signals.
Statistical backtesting and forecasting only; it does not place real trades or provide financial advice.

Install from the Pip menu: kivy, requests, pandas, numpy.
Optional dependencies for right-to-left text: arabic-reshaper, python-bidi.
"""
import os
import time
import threading
import json
import re
import urllib.request
import urllib.parse
import urllib.error
import webbrowser
import calendar
import math
import hashlib
import html as _html
import email.utils
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
import sources


BASE_URLS = ["https://data-api.binance.vision", "https://api.binance.com"]
SYMBOLS   = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT"]
CACHE_DIR = "cache"
DATA_DIR  = os.environ.get("LAB_DATA", "lab_data")
TF_DAYS   = {"1m": 7, "5m": 45, "15m": 90, "30m": 180, "1h": 365, "4h": 730, "12h": 730, "1d": 1825, "1w": 3650, "1M": 3650, "3M": 3650}
N_CANDLES = 90
TF_MS = {"1m": 60000, "5m": 300000, "15m": 900000, "30m": 1800000, "1h": 3600000, "4h": 14400000, "12h": 43200000, "1d": 86400000, "1w": 604800000, "1M": 2592000000, "3M": 7776000000}
CANDLE_TIMEFRAMES = ("1m", "5m", "15m", "30m", "1h", "4h", "12h", "1d", "1w", "1M", "3M")
HISTORY_CAP = 20                # keep only this many predictions on-device; older ones go to Telegram
HISTORY_SHOWN = 20              # cards drawn in the HISTORY tab
BOT_SCORE_HIT = 10              # points when direction was right
BOT_SCORE_MISS = -8             # points when direction was wrong
BOT_SCORE_TRADE_WIN = 5         # extra when SL/TP trade would have won
BOT_SCORE_TRADE_LOSS = -3       # extra when SL/TP trade would have lost
OUTBOX_TTL = 1800               # seconds before a queued Telegram signal is stale

_PREDICT_TFS = ["1m", "5m", "15m", "30m", "1h", "4h", "12h", "1d"]   # 1w/1M/3M have too little history for ML (CANDLES tab only)
TF_MIN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "12h": 720,
          "1d": 1440, "1w": 10080, "1M": 43200, "3M": 129600}
HORIZON_BARS = {"1m": 5, "5m": 3, "15m": 2, "30m": 2, "1h": 2, "4h": 2, "12h": 2, "1d": 2}
MOVE_K = 0.7        # a "meaningful move" = MOVE_K x ATR% x sqrt(horizon bars)


def span_name(tf, hz):
    """Real prediction horizon as text, e.g. 5m candles x 3 bars -> '15 min'."""
    m = TF_MIN[tf] * hz
    for unit, size in (("day", 1440), ("hour", 60), ("min", 1)):
        if m >= size and m % size == 0:
            n = m // size
            return f"{n} {unit}" + ("s" if n != 1 and unit != "min" else "")
    return f"{m} min"


def span_short(tf, hz):
    m = TF_MIN[tf] * hz
    for unit, size in (("d", 1440), ("h", 60), ("m", 1)):
        if m >= size and m % size == 0:
            return f"{m // size}{unit}"
    return f"{m}m"


MODES = {tf: dict(tf=tf, hz=HORIZON_BARS[tf], days=TF_DAYS[tf], move=MOVE_K,
                  retrain=max(30, min(500, 10080 // TF_MIN[tf])), name=span_name(tf, HORIZON_BARS[tf]))
         for tf in _PREDICT_TFS}

def regression_test_timeframe_keys():
    """Sanity checks for timeframe keys (Binance intervals are case-sensitive: 1m != 1M)."""
    assert all(tf in MODES and MODES[tf]["tf"] == tf for tf in _PREDICT_TFS)
    assert all(tf in TF_MS and tf in TF_MIN for tf in CANDLE_TIMEFRAMES)
    assert MODES["1m"]["name"] == "5 min" and MODES["5m"]["name"] == "15 min" and MODES["1h"]["name"] == "2 hours"
    assert "1m" != "1M"
    return True

TRAIN_FRAC = 0.5
START_CAP, FEE, SLIP = 1000.0, 0.001, 0.0005
COST = 2 * (FEE + SLIP) * 100

# top = only this fraction of the most confident bars (per side) can trigger a signal
PROFILES = {
    "low":  dict(risk=0.005, top=0.03, sl=1.0, tp=1.5),
    "mid":  dict(risk=0.010, top=0.08, sl=1.5, tp=2.0),
    "high": dict(risk=0.020, top=0.15, sl=2.0, tp=3.0),
}
# ================================================

BG    = (0.06, 0.07, 0.10, 1)
PANEL = (0.11, 0.13, 0.18, 1)
TEXT  = (0.90, 0.93, 0.98, 1)
MUTED = (0.58, 0.64, 0.74, 1)
GREEN = (0.15, 0.75, 0.50, 1)
RED   = (0.93, 0.30, 0.35, 1)
BLUE  = (0.25, 0.55, 1.00, 1)
AMBER = (0.95, 0.70, 0.20, 1)

def _klines(symbol, tf, start_ms=None, limit=1000, display=False):
    """Candles from the source chosen in SETTINGS (see sources.py). display=True = chart only: may use Binance as backup."""
    return sources.klines(symbol, tf, start_ms, limit, fallback=display)


def _to_rows(batch):
    # b[9] = taker-buy base volume (v20: used for order-flow features)
    return [[b[0], float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]),
             float(b[9]) if len(b) > 9 else float(b[5]) * 0.5] for b in batch]


def _frame(rows):
    df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "vol", "tb"])
    return df.drop_duplicates("t").reset_index(drop=True)


def cache_path(symbol, tf):
    src = sources.active()          # series of different sources are never mixed in one file
    pre = "" if src == "binance" else src + "_"
    return os.path.join(CACHE_DIR, f"{pre}{symbol.replace('/', '_')}_{tf}.csv")


def has_cache(symbol, tf):
    try:
        return os.path.exists(cache_path(symbol, tf))
    except Exception:
        return False


def fetch_recent(symbol, tf):
    return _frame(_to_rows(_klines(symbol, tf, None, 200, display=True)))


def candle_end_ms(open_ms, timeframe):
    if timeframe in ("1M", "3M"):
        d = pd.to_datetime(int(open_ms), unit="ms", utc=True)
        month0 = (d.year * 12 + d.month - 1)
        months = 1 if timeframe == "1M" else 3
        next_index = (month0 // months + 1) * months
        year, m0 = divmod(next_index, 12)
        return int(pd.Timestamp(year=year, month=m0 + 1, day=1, tz="UTC").timestamp() * 1000)
    return int(open_ms) + TF_MS[timeframe]


def fetch_klines_custom(symbol, timeframe, limit=200):
    """Fetch Binance intervals; build 3M candles from three calendar 1M candles."""
    supported = tuple(TF_MS) + ("1M", "3M")
    if timeframe not in supported:
        raise ValueError("Unsupported candle timeframe: " + str(timeframe))
    limit = max(1, min(int(limit), 1000))
    if timeframe != "3M":
        return _frame(_to_rows(_klines(symbol, timeframe, None, limit, display=True)))
    monthly = _frame(_to_rows(_klines(symbol, "1M", None, min(1000, limit * 3), display=True)))
    if monthly.empty:
        return monthly
    monthly["_period"] = pd.to_datetime(monthly["t"], unit="ms", utc=True).map(lambda d: (d.year * 12 + d.month - 1) // 3)
    out = []
    for _, g in monthly.groupby("_period", sort=True):
        if len(g) != 3:
            continue
        out.append([int(g.iloc[0]["t"]), float(g.iloc[0]["open"]), float(g["high"].max()),
                    float(g["low"].min()), float(g.iloc[-1]["close"]), float(g["vol"].sum()), float(g["tb"].sum())])
    return _frame(out).tail(limit).reset_index(drop=True)


# How many future candles the pure pattern forecast draws (keep short — realism drops fast).
CANDLE_FORECAST_N = 2


def _ohlc_parts(row):
    o, h, l, c = (float(row[k]) for k in ("open", "high", "low", "close"))
    span = max(h - l, abs(c) * 1e-12)
    body = abs(c - o)
    upper = h - max(o, c)
    lower = min(o, c) - l
    return o, h, l, c, span, body, upper, lower, c >= o


def detect_candle_patterns(candles):
    """Rich multi-pattern detector on the latest closed candles (pure OHLC shapes).
    Returns a ranked list of matches: strongest / most recent first.
    Each item: pattern, bias (bullish|bearish|neutral), strength 0..1, bars (1-5), detail."""
    if candles is None or len(candles) == 0:
        return [{"pattern": "Insufficient data", "bias": "neutral", "strength": 0.0, "bars": 0,
                 "detail": "No candles available."}]
    d = candles.reset_index(drop=True)
    n = len(d)
    hits = []

    def add(name, bias, strength, bars, detail=""):
        hits.append({"pattern": name, "bias": bias, "strength": float(strength),
                     "bars": int(bars), "detail": detail})

    # --- single-candle (last bar) ---
    o, h, l, c, span, body, upper, lower, bull = _ohlc_parts(d.iloc[-1])
    br = body / span
    detail1 = f"O {fmt_price(o)} H {fmt_price(h)} L {fmt_price(l)} C {fmt_price(c)}"
    if br <= 0.08:
        add("Doji", "neutral", 0.55, 1, detail1)
    elif br <= 0.18 and upper > body * 0.6 and lower > body * 0.6:
        add("Spinning top", "neutral", 0.40, 1, detail1)
    elif br >= 0.85 and upper <= body * 0.12 and lower <= body * 0.12:
        add("Bullish marubozu" if bull else "Bearish marubozu",
            "bullish" if bull else "bearish", 0.70, 1, detail1)
    elif lower >= body * 2.0 and upper <= body * 0.6 and br < 0.40:
        if n >= 2 and c < float(d.iloc[-2]["close"]):
            add("Hanging man", "bearish", 0.62, 1, detail1)
        else:
            add("Hammer", "bullish", 0.68, 1, detail1)
    elif upper >= body * 2.0 and lower <= body * 0.6 and br < 0.40:
        if n >= 2 and c > float(d.iloc[-2]["close"]):
            add("Shooting star", "bearish", 0.68, 1, detail1)
        else:
            add("Inverted hammer", "bullish", 0.55, 1, detail1)
    elif lower >= body * 1.5 and upper <= body * 0.35 and bull and br < 0.50:
        add("Dragonfly doji-like", "bullish", 0.50, 1, detail1)
    elif upper >= body * 1.5 and lower <= body * 0.35 and not bull and br < 0.50:
        add("Gravestone doji-like", "bearish", 0.50, 1, detail1)
    else:
        add("Bullish candle" if bull else "Bearish candle",
            "bullish" if bull else "bearish", 0.25 + 0.35 * br, 1, detail1)

    # --- two-candle ---
    if n >= 2:
        p = d.iloc[-2]
        po, ph, pl, pc, pspan, pbody, _, _, pbull = _ohlc_parts(p)
        # Engulfing
        if bull and not pbull and o <= pc and c >= po and body > pbody * 1.05:
            add("Bullish engulfing", "bullish", min(0.95, 0.72 + 0.15 * (body / (pspan + 1e-12))), 2, detail1)
        elif not bull and pbull and o >= pc and c <= po and body > pbody * 1.05:
            add("Bearish engulfing", "bearish", min(0.95, 0.72 + 0.15 * (body / (pspan + 1e-12))), 2, detail1)
        # Harami
        if not pbull and bull and o > pc and c < po and body < pbody * 0.7:
            add("Bullish harami", "bullish", 0.58, 2, detail1)
        elif pbull and not bull and o < pc and c > po and body < pbody * 0.7:
            add("Bearish harami", "bearish", 0.58, 2, detail1)
        # Piercing / Dark cloud
        mid_p = (po + pc) / 2
        if not pbull and bull and o < pl and c > mid_p and c < po:
            add("Piercing line", "bullish", 0.72, 2, detail1)
        elif pbull and not bull and o > ph and c < mid_p and c > po:
            add("Dark cloud cover", "bearish", 0.72, 2, detail1)
        # Tweezer
        if abs(l - pl) / (span + 1e-12) < 0.08 and not pbull and bull:
            add("Tweezer bottom", "bullish", 0.60, 2, detail1)
        elif abs(h - ph) / (span + 1e-12) < 0.08 and pbull and not bull:
            add("Tweezer top", "bearish", 0.60, 2, detail1)
        # Inside / Outside bar
        if h < ph and l > pl:
            add("Inside bar", "neutral", 0.35, 2, detail1)
        elif h > ph and l < pl:
            add("Outside bar", "bullish" if bull else "bearish", 0.45, 2, detail1)

    # --- three-candle ---
    if n >= 3:
        a, b = d.iloc[-3], d.iloc[-2]
        ao, _, _, ac, aspan, abody, _, _, abull = _ohlc_parts(a)
        bo, _, _, bc, _, bbody, _, _, bbull = _ohlc_parts(b)
        mid_a = (ao + ac) / 2
        small_mid = bbody <= abody * 0.45
        # Morning / Evening star
        if not abull and small_mid and bull and c >= mid_a and body > bbody:
            add("Morning star", "bullish", 0.88, 3, detail1)
        elif abull and small_mid and not bull and c <= mid_a and body > bbody:
            add("Evening star", "bearish", 0.88, 3, detail1)
        # Three white soldiers / black crows
        rows3 = [d.iloc[-3], d.iloc[-2], d.iloc[-1]]
        bodies = []
        ok_soldiers = True
        ok_crows = True
        for i, r in enumerate(rows3):
            ro, rh, rl, rc, rsp, rbd, _, _, rbull = _ohlc_parts(r)
            bodies.append(rbd)
            if not rbull or rbd / rsp < 0.45:
                ok_soldiers = False
            if rbull or rbd / rsp < 0.45:
                ok_crows = False
            if i > 0:
                prev_c = float(rows3[i - 1]["close"])
                prev_o = float(rows3[i - 1]["open"])
                if rc <= prev_c or ro < prev_o:
                    ok_soldiers = False
                if rc >= prev_c or ro > prev_o:
                    ok_crows = False
        if ok_soldiers:
            add("Three white soldiers", "bullish", 0.90, 3, detail1)
        if ok_crows:
            add("Three black crows", "bearish", 0.90, 3, detail1)
        # Three inside up / down (harami + confirmation)
        if n >= 3:
            if not abull and bbull and bo > ac and bc < ao and bbody < abody * 0.7 and bull and c > bo:
                add("Three inside up", "bullish", 0.78, 3, detail1)
            if abull and not bbull and bo < ac and bc > ao and bbody < abody * 0.7 and not bull and c < bo:
                add("Three inside down", "bearish", 0.78, 3, detail1)

    # --- four / five candle (rising/falling three methods, approx) ---
    if n >= 5:
        r0, r1, r2, r3, r4 = (d.iloc[i] for i in range(-5, 0))
        o0, _, _, c0, _, b0, _, _, bull0 = _ohlc_parts(r0)
        o4, _, _, c4, _, b4, _, _, bull4 = _ohlc_parts(r4)
        mids = [_ohlc_parts(d.iloc[i]) for i in range(-4, -1)]
        small_counter = all(m[5] < b0 * 0.6 for m in mids)
        inside_range = all(m[2] >= float(r0["low"]) and m[1] <= float(r0["high"]) for m in mids)
        if bull0 and small_counter and inside_range and bull4 and c4 > c0:
            add("Rising three methods", "bullish", 0.82, 5, detail1)
        if not bull0 and small_counter and inside_range and not bull4 and c4 < c0:
            add("Falling three methods", "bearish", 0.82, 5, detail1)

    # Rank: higher strength first; multi-bar slightly preferred on ties
    hits.sort(key=lambda x: (x["strength"], x["bars"]), reverse=True)
    # Deduplicate by name keeping best
    seen, uniq = set(), []
    for h in hits:
        if h["pattern"] not in seen:
            seen.add(h["pattern"])
            uniq.append(h)
    return uniq or [{"pattern": "No clear pattern", "bias": "neutral", "strength": 0.0, "bars": 1,
                     "detail": detail1 if n else ""}]


def detect_candle_pattern(candles):
    """Backward-compatible single best pattern (strongest match)."""
    hits = detect_candle_patterns(candles)
    best = hits[0]
    return {"pattern": best["pattern"], "bias": best["bias"], "detail": best.get("detail", ""),
            "strength": best.get("strength", 0.0), "bars": best.get("bars", 1), "all": hits}


# Pattern → expected direction for the next 1–2 bars only (pure classical bias).
#  +1 bullish continuation, -1 bearish, 0 indecision / both ways possible.
_PATTERN_DIR = {
    "Bullish engulfing": 1, "Bearish engulfing": -1,
    "Morning star": 1, "Evening star": -1,
    "Three white soldiers": 1, "Three black crows": -1,
    "Hammer": 1, "Hanging man": -1, "Shooting star": -1, "Inverted hammer": 1,
    "Piercing line": 1, "Dark cloud cover": -1,
    "Bullish harami": 1, "Bearish harami": -1,
    "Tweezer bottom": 1, "Tweezer top": -1,
    "Three inside up": 1, "Three inside down": -1,
    "Rising three methods": 1, "Falling three methods": -1,
    "Bullish marubozu": 1, "Bearish marubozu": -1,
    "Dragonfly doji-like": 1, "Gravestone doji-like": -1,
    "Doji": 0, "Spinning top": 0, "Inside bar": 0, "Outside bar": 0,
    "Bullish candle": 1, "Bearish candle": -1,
}


def _recent_candle_stats(d, lookback=24):
    """Median geometry of recent real candles — used so forecast bars look like this market."""
    tail = d.tail(min(lookback, len(d)))
    spans, bodies, uppers, lowers, gaps = [], [], [], [], []
    prev_c = None
    for _, r in tail.iterrows():
        o, h, l, c, span, body, upper, lower, _ = _ohlc_parts(r)
        spans.append(span)
        bodies.append(body / span)
        uppers.append(upper / span)
        lowers.append(lower / span)
        if prev_c is not None:
            gaps.append((o - prev_c) / span)
        prev_c = c
    def med(xs, default=0.0):
        return float(np.median(xs)) if xs else default
    atr = med(spans, float(d["close"].iloc[-1]) * 1e-4)
    atr = max(atr, float(d["close"].iloc[-1]) * 1e-6)
    return {
        "atr": atr,
        "body_frac": float(np.clip(med(bodies, 0.45), 0.12, 0.85)),
        "upper_frac": float(np.clip(med(uppers, 0.25), 0.05, 0.55)),
        "lower_frac": float(np.clip(med(lowers, 0.25), 0.05, 0.55)),
        "gap_frac": float(np.clip(med(gaps, 0.0), -0.15, 0.15)),
        # typical bullish / bearish body from same window
        "bull_body": float(np.clip(np.median([b for b, r in zip(bodies, tail.itertuples())
                                              if r.close >= r.open] or [0.5]), 0.15, 0.85)),
        "bear_body": float(np.clip(np.median([b for b, r in zip(bodies, tail.itertuples())
                                              if r.close < r.open] or [0.5]), 0.15, 0.85)),
    }


def _build_one_candle(open_px, direction, stats, strength, step_i=0):
    """One realistic OHLC bar: open near prev close, size from recent ATR, wicks from recent ratios."""
    atr = stats["atr"]
    # second bar is a bit smaller / less committed
    scale = (0.85 if step_i == 0 else 0.65) * (0.55 + 0.45 * float(strength))
    span = atr * scale
    # tiny gap like real crypto (usually opens near previous close)
    gap = atr * stats["gap_frac"] * 0.4
    o = open_px + gap
    if direction > 0:
        body_f = stats["bull_body"]
        # continuation often has slightly longer lower wick absorption
        lo_f = max(stats["lower_frac"], 0.12)
        up_f = max(0.08, stats["upper_frac"] * 0.85)
        body = span * body_f
        c = o + body
    elif direction < 0:
        body_f = stats["bear_body"]
        up_f = max(stats["upper_frac"], 0.12)
        lo_f = max(0.08, stats["lower_frac"] * 0.85)
        body = span * body_f
        c = o - body
    else:
        # indecision: small body, balanced wicks (doji / spinning style)
        body_f = min(0.22, stats["body_frac"] * 0.45)
        body = span * body_f
        lo_f = up_f = max(0.25, (1.0 - body_f) * 0.5)
        c = o + body * (0.3 if step_i % 2 == 0 else -0.3)

    # renormalize wick fractions to remaining span outside body
    wick_budget = max(span - abs(c - o), span * 0.15)
    total_w = lo_f + up_f + 1e-9
    lower = wick_budget * (lo_f / total_w)
    upper = wick_budget * (up_f / total_w)
    hi = max(o, c) + upper
    lo = min(o, c) - lower
    lo = max(lo, open_px * 1e-6)
    hi = max(hi, lo * 1.00001)
    o = min(max(o, lo), hi)
    c = min(max(c, lo), hi)
    return float(o), float(hi), float(lo), float(c)


def forecast_pattern_candles(candles, n_ahead=None, timeframe="5m"):
    """Pure pattern forecast of the next 1–2 candles only.
    Geometry is taken from recent real bars (ATR, body/wick ratios, typical gap)
    so the sketch looks like this market — not a cartoon template."""
    n_ahead = int(n_ahead or CANDLE_FORECAST_N)
    n_ahead = max(1, min(2, n_ahead))  # hard cap: only next two bars
    if candles is None or len(candles) < 3:
        raise ValueError("At least three closed candles are required")
    d = candles.reset_index(drop=True)
    hits = detect_candle_patterns(d)
    best = hits[0]
    name, bias, strength = best["pattern"], best["bias"], float(best.get("strength", 0.3))
    side = _PATTERN_DIR.get(name)
    if side is None:
        side = 1 if bias == "bullish" else (-1 if bias == "bearish" else 0)

    stats = _recent_candle_stats(d)
    last_c = float(d["close"].iloc[-1])
    last_t = int(d["t"].iloc[-1])
    tf_ms = TF_MS.get(timeframe, 300000)

    # Direction plan for the two bars:
    # strong pattern → both bars in bias direction
    # medium → first with bias, second smaller / mixed
    # weak / neutral → indecision then slight bias
    if side == 0 or strength < 0.35:
        dirs = [0, 0] if n_ahead == 2 else [0]
    elif strength >= 0.70:
        dirs = [side, side] if n_ahead == 2 else [side]
    else:
        dirs = [side, 0] if n_ahead == 2 else [side]

    rows = []
    price = last_c
    for i in range(n_ahead):
        o, h, l, c = _build_one_candle(price, dirs[i], stats, strength, step_i=i)
        t = last_t + (i + 1) * tf_ms
        rows.append({"t": t, "open": o, "high": h, "low": l, "close": c,
                     "vol": 0.0, "tb": 0.0, "forecast": 1})
        price = c

    forecast_df = pd.DataFrame(rows)
    projected = float(forecast_df["close"].iloc[-1])
    return {
        "pattern": best,
        "all_patterns": hits[:6],
        "side": int(side),
        "strength": strength,
        "price": last_c,
        "projected": projected,
        "forecast": forecast_df,
        "n_ahead": n_ahead,
        "note": "Next-2 pattern sketch from this market's own candle geometry; not a guarantee.",
    }


def analyze_candle_heuristic(candles, timeframe="5m"):
    """Pattern-only analysis + 1–2 candle shape forecast (no trend/momentum mix)."""
    r = forecast_pattern_candles(candles, CANDLE_FORECAST_N, timeframe)
    best = r["pattern"]
    return {
        "pattern": {"pattern": best["pattern"], "bias": best["bias"],
                    "detail": best.get("detail", ""), "strength": best.get("strength", 0.0),
                    "bars": best.get("bars", 1)},
        "all_patterns": r["all_patterns"],
        "score": (1 if r["side"] > 0 else -1 if r["side"] < 0 else 0) * r["strength"],
        "side": r["side"],
        "price": r["price"],
        "projected": r["projected"],
        "forecast": r["forecast"],
        "n_ahead": r["n_ahead"],
        "strength": r["strength"],
        "note": r["note"],
        "trend_return": 0.0,
        "momentum_return": 0.0,
        "trend_label": "n/a (pattern-only)",
        "momentum_label": "n/a (pattern-only)",
    }


def _download(symbol, tf, since):
    rows = []
    while True:
        batch = _klines(symbol, tf, since)
        if not batch:
            break
        rows += _to_rows(batch)
        since = batch[-1][0] + 1
        if len(batch) < 1000:
            break
    return rows


def find_gaps(df, tf):
    """Number of missing candles inside the stored series."""
    if len(df) < 2 or tf not in TF_MS:
        return 0
    d = np.diff(df["t"].values.astype("int64"))
    return int(((d[d != TF_MS[tf]]) // TF_MS[tf] - 1).clip(min=0).sum())


def clean_frame(df, tf, min_keep=800):
    """Sort, drop duplicates and cut at data gaps: keep the latest contiguous block
    (or the longest one when the latest is too short)."""
    df = df.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    if "tb" not in df.columns:
        df["tb"] = df["vol"] * 0.5
    if len(df) < 2 or tf not in TF_MS:
        return df
    brk = np.where(np.diff(df["t"].values.astype("int64")) != TF_MS[tf])[0] + 1
    if len(brk) == 0:
        return df
    bounds = [0] + list(brk) + [len(df)]
    segs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    a, b = segs[-1]
    if b - a < min_keep:
        a, b = max(segs, key=lambda x: x[1] - x[0])
    return df.iloc[a:b].reset_index(drop=True)


def fetch_data(symbol, tf, days, force=False):
    if tf == "3M":
        return fetch_klines_custom(symbol, tf, 1000)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        if has_cache(symbol, tf) and not force:
            cached = pd.read_csv(cache_path(symbol, tf))
            if "tb" in cached.columns and len(cached):      # old v19 caches have no taker-buy column
                return cached
    except Exception:
        pass
    df = _frame(_download(symbol, tf, int(time.time() * 1000) - days * 24 * 3600 * 1000))
    try:
        df.to_csv(cache_path(symbol, tf), index=False)
    except Exception:
        pass
    return df


def update_data(symbol, tf, raw):
    """Append candles newer than the last stored one (3M is rebuilt from monthly candles)."""
    if tf == "3M":
        return fetch_klines_custom(symbol, tf, 1000)
    rows = _download(symbol, tf, int(raw["t"].iloc[-1]))
    if rows:
        raw = pd.concat([raw, _frame(rows)]).drop_duplicates("t", keep="last")
        raw = raw.sort_values("t").reset_index(drop=True)
        try:
            raw.to_csv(cache_path(symbol, tf), index=False)
        except Exception:
            pass
    return raw


# ---------------- futures funding rate (optional; neutral zeros when unreachable) ----------------
FAPI_URL = "https://fapi.binance.com"
_FUND_FAIL = {}


def fetch_funding(symbol, days=800):
    """Funding-rate history (8h). Cached for 4 hours. Returns None if the futures API is unreachable."""
    path = os.path.join(CACHE_DIR, "fund_" + symbol.replace("/", "_") + ".csv")
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < 4 * 3600:
            return pd.read_csv(path)
    except Exception:
        pass
    if time.time() - _FUND_FAIL.get(symbol, 0.0) < 1800:       # failed in the last 30 min: do not wait for it again
        try:
            return pd.read_csv(path) if os.path.exists(path) else None
        except Exception:
            return None
    try:
        rows, start = [], int(time.time() * 1000) - days * 86400000
        while True:
            r = requests.get(FAPI_URL + "/fapi/v1/fundingRate", timeout=(4, 8),
                             params={"symbol": symbol.replace("/", ""), "startTime": start, "limit": 1000})
            r.raise_for_status()
            b = r.json()
            if not b:
                break
            rows += [[int(x["fundingTime"]), float(x["fundingRate"])] for x in b]
            start = int(b[-1]["fundingTime"]) + 1
            if len(b) < 1000:
                break
        if not rows:
            return None
        df = pd.DataFrame(rows, columns=["t", "rate"]).drop_duplicates("t").sort_values("t").reset_index(drop=True)
        try:
            df.to_csv(path, index=False)
        except Exception:
            pass
        return df
    except Exception:
        _FUND_FAIL[symbol] = time.time()
        try:
            if os.path.exists(path):
                return pd.read_csv(path)
        except Exception:
            pass
        return None


EMBARGO = 5            # extra bars between the last usable training label and the first predicted bar
EV_MARGIN = 0.02       # calibrated win probability must beat the break-even level by this much
MIN_TRADES = 30        # fewer trades than this cannot earn a PROMISING grade
FINAL_FRAC = 0.15      # last part of the out-of-sample period is reported separately as a "final test"
POOL_MAX_ROWS = 24000  # newest rows used for training (all coins pooled)
POOL_PAPER_ROWS = 6000  # lighter pool for paper scans on weak hosts (Render free)
REGIME_LO, REGIME_HI = 0.08, 0.97   # ATR percentile band in which signals are allowed

try:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    GBM_BACKEND = "sklearn"
except Exception:       # phone without scikit-learn: numpy-only boosted stumps are used instead
    GBM_BACKEND = "lite"

FEATS = ["ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "ret_48",
         "rsi", "rsi_slow", "atr_pct", "atr_rank", "rv_12", "rv_48", "rv_ratio",
         "macd_h", "bb_pb", "stoch", "d_ema20", "d_ema50", "d_ema200",
         "hi20", "lo20", "hi50", "lo50", "vol_z", "tb_ratio", "tb_z",
         "btc_r1", "btc_r1_l1", "btc_r3_l1", "btc_r6", "rel_btc6",
         "fund", "fund_z", "h_sin", "h_cos", "dow_sin", "dow_cos"]


def rsi(c, n=14):
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-12))


def make_features(df, hz, tf="1h", btc=None, fund=None):
    """Features known at the CLOSE of each candle (no look-ahead).
    btc  = BTC candles (same timeframe) for lead/lag features; fund = funding-rate frame or None."""
    df = df.copy().reset_index(drop=True)
    df["t"] = df["t"].astype("int64")
    c, h, l, v = df["close"], df["high"], df["low"], df["vol"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    for n in (1, 3, 6, 12, 24, 48):
        df[f"ret_{n}"] = c.pct_change(n)
    df["rsi"] = rsi(c)
    df["rsi_slow"] = rsi(c, 56)                       # slower RSI = a longer-timeframe view of the same data
    df["atr_pct"] = df["atr"] / c
    df["atr_rank"] = df["atr_pct"].rolling(500, min_periods=100).rank(pct=True)
    lr = np.log(c).diff()
    df["rv_12"] = lr.rolling(12).std()
    df["rv_48"] = lr.rolling(48).std()
    df["rv_ratio"] = df["rv_12"] / (df["rv_48"] + 1e-12)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["macd_h"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    df["bb_pb"] = (c - m20) / (2 * s20 + 1e-12)
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    df["stoch"] = (c - ll) / (hh - ll + 1e-12)
    df["d_ema20"] = c / c.ewm(span=20, adjust=False).mean() - 1
    df["d_ema50"] = c / c.ewm(span=50, adjust=False).mean() - 1
    df["d_ema200"] = c / c.ewm(span=200, adjust=False).mean() - 1
    for n in (20, 50):
        df[f"hi{n}"] = c / h.rolling(n).max() - 1
        df[f"lo{n}"] = c / l.rolling(n).min() - 1
    win = max(20, min(48, 2880 // TF_MIN[tf]))        # volume window shrinks for slow timeframes
    df["vol_z"] = (v - v.rolling(win).mean()) / (v.rolling(win).std() + 1e-12)
    tbr = df["tb"] / (v + 1e-12) if "tb" in df.columns else pd.Series(0.5, index=df.index)
    df["tb_ratio"] = tbr - 0.5                        # >0 = more aggressive buying than selling
    df["tb_z"] = (tbr - tbr.rolling(win).mean()) / (tbr.rolling(win).std() + 1e-12)
    dt = pd.to_datetime(df["t"], unit="ms")
    if TF_MIN[tf] < 1440:
        hour = dt.dt.hour + dt.dt.minute / 60.0
        df["h_sin"], df["h_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    else:                                             # hour of day is meaningless for daily candles
        df["h_sin"], df["h_cos"] = 0.0, 0.0
    dow = dt.dt.dayofweek
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    # BTC lead/lag (BTC itself falls back to its own series)
    bc = c
    if btc is not None and len(btc):
        m = btc.drop_duplicates("t").set_index("t")["close"]
        bc2 = pd.Series(m.reindex(df["t"].values).values, index=df.index).ffill().bfill()
        if bc2.notna().all():
            bc = bc2
    df["btc_r1"] = bc.pct_change(1)
    df["btc_r1_l1"] = df["btc_r1"].shift(1)
    df["btc_r3_l1"] = bc.pct_change(3).shift(1)
    df["btc_r6"] = bc.pct_change(6)
    df["rel_btc6"] = df["ret_6"] - df["btc_r6"]
    # funding rate (neutral zeros when the futures API is not reachable)
    df["fund"], df["fund_z"] = 0.0, 0.0
    if fund is not None and len(fund) > 3:
        fd = fund.sort_values("t").copy()
        fd["t"] = fd["t"].astype("int64")
        r = fd["rate"]
        fd["fr"] = r * 1e4
        fd["fz"] = ((r - r.rolling(21, min_periods=5).mean()) / (r.rolling(21, min_periods=5).std() + 1e-9)).clip(-5, 5)
        mg = pd.merge_asof(df[["t"]], fd[["t", "fr", "fz"]], on="t", direction="backward")
        df["fund"], df["fund_z"] = mg["fr"].fillna(0.0).values, mg["fz"].fillna(0.0).values
    # regression target: real return hz bars ahead, clipped to +-6 ATR
    fwd = c.shift(-hz) / c - 1
    lim = 6 * df["atr_pct"] * hz ** 0.5
    df["fwd"] = fwd.clip(-lim, lim)
    df["regime_ok"] = ((df["atr_rank"] >= REGIME_LO) & (df["atr_rank"] <= REGIME_HI)).astype(float)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def add_labels(df, hz, p):
    """TRIPLE-BARRIER labels, simulated exactly like backtest(): enter at the next open, stop = sl x ATR,
    target = tp x ATR, stop checked first inside a candle, time exit at the close of bar t+hz.
    y_up = 1 when a LONG would have been a winner, y_dn = 1 when a SHORT would have been (NaN when unresolved)."""
    n = len(df)
    o, h, l, c, atr = (df[k].values.astype(float) for k in ("open", "high", "low", "close", "atr"))

    def sh(a, k):
        out = np.full(n, np.nan)
        if k < n:
            out[:n - k] = a[k:]
        return out

    entry, exit_c = sh(o, 1), sh(c, hz)
    valid = np.isfinite(entry) & np.isfinite(atr) & np.isfinite(exit_c)
    df = df.copy()
    for d, col in ((1, "y_up"), (-1, "y_dn")):
        sl, tp = entry - d * p["sl"] * atr, entry + d * p["tp"] * atr
        res = np.full(n, np.nan)
        res[valid] = 0.0
        alive = valid.copy()
        with np.errstate(invalid="ignore"):
            for k in range(1, hz + 1):
                hi, lo = sh(h, k), sh(l, k)
                if d == 1:
                    hit_sl = alive & (lo <= sl)
                    hit_tp = alive & ~hit_sl & (hi >= tp)
                else:
                    hit_sl = alive & (hi >= sl)
                    hit_tp = alive & ~hit_sl & (lo <= tp)
                res[hit_tp] = 1.0
                alive &= ~(hit_sl | hit_tp)
            net = d * (exit_c - entry) / entry * 100          # time exit: a win only if it beats costs
            res[alive & (net > COST)] = 1.0
        df[col] = res
    return df


# ---------------------------- models ----------------------------------
def _z(X, mu, sd):
    return np.clip((X - mu) / sd, -5, 5)


def fit_logreg(X, y, l2=20.0, iters=300, lr=0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = _z(X, mu, sd)
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ w + b, -30, 30)))
        g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return mu, sd, w, b


def predict_logreg(m, X):
    mu, sd, w, b = m
    return 1 / (1 + np.exp(-np.clip(_z(X, mu, sd) @ w + b, -30, 30)))


def fit_ridge(X, y, lam=50.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = _z(X, mu, sd)
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return mu, sd, w, ym


def predict_ridge(m, X):
    mu, sd, w, ym = m
    return _z(X, mu, sd) @ w + ym


def _bin_edges(X, nb=16):
    qs = np.linspace(0, 1, nb + 1)[1:-1]
    return [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]


def _bin(X, edges):
    return np.stack([np.searchsorted(edges[j], X[:, j], side="left") for j in range(X.shape[1])], 1).astype(np.int32)


def fit_stumps(X, y, kind, rounds=40, lr=0.1, l2=20.0, min_leaf=60, nb=16):
    """Numpy-only gradient boosting with one-split trees (an additive non-linear model)."""
    edges = _bin_edges(X, nb)
    Xb = _bin(X, edges)
    n, f = Xb.shape
    if kind == "clf":
        p0 = min(max(float(y.mean()), 1e-4), 1 - 1e-4)
        F0 = float(np.log(p0 / (1 - p0)))
    else:
        F0 = float(y.mean())
    F = np.full(n, F0)
    cl_all = [np.cumsum(np.bincount(Xb[:, j], minlength=nb))[:-1] for j in range(f)]
    stumps = []
    for _ in range(rounds):
        if kind == "clf":
            q = 1 / (1 + np.exp(-F))
            g, hs = y - q, q * (1 - q) + 1e-6
        else:
            g, hs = y - F, np.ones(n)
        G, H = g.sum(), hs.sum()
        base = G * G / (H + l2)
        best = None
        for j in range(f):
            gb = np.cumsum(np.bincount(Xb[:, j], weights=g, minlength=nb))[:-1]
            hb = np.cumsum(np.bincount(Xb[:, j], weights=hs, minlength=nb))[:-1]
            cl = cl_all[j]
            okm = (cl >= min_leaf) & ((n - cl) >= min_leaf)
            if not okm.any():
                continue
            gain = np.where(okm, gb ** 2 / (hb + l2) + (G - gb) ** 2 / (H - hb + l2) - base, -np.inf)
            k = int(np.argmax(gain))
            if best is None or gain[k] > best[0]:
                best = (gain[k], j, k, gb[k] / (hb[k] + l2), (G - gb[k]) / (H - hb[k] + l2))
        if best is None or best[0] <= 1e-9:
            break
        _, j, k, vl, vr = best
        F += lr * np.where(Xb[:, j] <= k, vl, vr)
        stumps.append((j, k, vl, vr))
    return {"edges": edges, "stumps": stumps, "F0": F0, "lr": lr, "kind": kind}


def predict_stumps(m, X):
    Xb = _bin(X, m["edges"])
    F = np.full(len(X), m["F0"])
    for j, k, vl, vr in m["stumps"]:
        F += m["lr"] * np.where(Xb[:, j] <= k, vl, vr)
    return 1 / (1 + np.exp(-np.clip(F, -30, 30))) if m["kind"] == "clf" else F


def fit_gbm(X, y, kind, lite=False):
    scale = 1.0
    if kind == "reg":
        scale = float(y.std()) + 1e-12
        y = y / scale
    # lite = phone-style numpy stumps (fast). Paper live scans must use this on weak hosts.
    if (not lite) and GBM_BACKEND == "sklearn":
        n_iter = 40 if len(X) <= 8000 else 60
        if kind == "clf":
            mdl = HistGradientBoostingClassifier(max_depth=3, max_iter=n_iter, learning_rate=0.06,
                                                 min_samples_leaf=80, l2_regularization=1.0, random_state=0)
            mdl.fit(X, y.astype(int))
        else:
            mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=n_iter, learning_rate=0.06,
                                                min_samples_leaf=80, l2_regularization=1.0, random_state=0)
            mdl.fit(X, y)
        return ("sk", mdl, kind, scale)
    return ("lite", fit_stumps(X, y, kind), kind, scale)


def predict_gbm(g, X):
    if g[0] == "sk":
        return g[1].predict_proba(X)[:, 1] if g[2] == "clf" else g[1].predict(X) * g[3]
    out = predict_stumps(g[1], X)
    return out if g[2] == "clf" else out * g[3]


def fit_models(tr, lite=False):
    X = tr[FEATS].values.astype(float)
    yu, yd, r = (tr[k].values.astype(float) for k in ("y_up", "y_dn", "fwd"))
    return {"lu": fit_logreg(X, yu), "ld": fit_logreg(X, yd), "lr": fit_ridge(X, r),
            "gu": fit_gbm(X, yu, "clf", lite=lite), "gd": fit_gbm(X, yd, "clf", lite=lite),
            "gr": fit_gbm(X, r, "reg", lite=lite)}


def predict_models(m, X):
    """Ensemble = average of logistic/ridge and boosted-tree models."""
    pu = 0.5 * (predict_logreg(m["lu"], X) + predict_gbm(m["gu"], X))
    pdn = 0.5 * (predict_logreg(m["ld"], X) + predict_gbm(m["gd"], X))
    er = 0.5 * (predict_ridge(m["lr"], X) + predict_gbm(m["gr"], X))
    return pu, pdn, er


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_platt(p, y, iters=30):
    """Platt scaling: calibrated = sigmoid(a * logit(p) + b), a >= 0."""
    y = np.asarray(y, dtype=float)
    base = float(np.clip(y.mean() if len(y) else 0.5, 1e-3, 1 - 1e-3))
    if len(y) < 50 or y.min() == y.max():
        return (0.0, float(_logit(base)))
    z = _logit(p)
    a, b = 1.0, 0.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(a * z + b)))
        g = q - y
        w = q * (1 - q) + 1e-9
        ga, gb = (g * z).mean() + 1e-3 * (a - 1), g.mean()
        haa, hab, hbb = (w * z * z).mean() + 1e-3, (w * z).mean(), w.mean() + 1e-9
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        a, b = a - (hbb * ga - hab * gb) / det, b - (haa * gb - hab * ga) / det
        a = min(max(a, 0.0), 3.0)
    return (a, b)


def apply_platt(pl, p):
    return 1 / (1 + np.exp(-(pl[0] * _logit(p) + pl[1])))


def auc_score(y, p):
    r = pd.Series(p).rank().values
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_ci(y, p, n_boot=150, seed=0, block=20):
    """95% MOVING-BLOCK bootstrap interval for AUC: keeps the autocorrelation of overlapping horizons,
    so it is much wider (more honest) than a plain bootstrap."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    block = max(5, min(int(block), n // 4 or 5))
    nb = int(np.ceil(n / block))
    vals = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block + 1), nb)
        b = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        if y[b].min() == y[b].max():
            continue
        vals.append(auc_score(y[b], p[b]))
    if len(vals) < 20:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (float(lo), float(hi))


def wilson(k, n, z=1.96):
    """95% Wilson interval for a hit rate k/n."""
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    m = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - m) / d, (c + m) / d)


# ---------------- ONE shared pipeline for backtest and live prediction ----------------
def build_frames(raw, mode, p, sym=None, peers=None, fund=None):
    """Feature+label frames for the chosen coin (own) and for the other coins (peers, used for pooled training)."""
    hz, tf = mode["hz"], mode["tf"]
    tfm, now_ms = TF_MS[tf], int(time.time() * 1000)
    peers = {k: v for k, v in (peers or {}).items() if v is not None and len(v)}
    fund = fund or {}

    def closed(r):
        r = clean_frame(r, tf)
        return r[r["t"] + tfm <= now_ms].reset_index(drop=True)

    own_raw = closed(raw)
    btc_raw = own_raw if (sym or "").startswith("BTC") else (closed(peers["BTC/USDT"]) if "BTC/USDT" in peers else None)

    def prep(r, key):
        f = add_labels(make_features(r, hz, tf, btc_raw, fund.get(key)), hz, p)
        return f.dropna(subset=FEATS + ["atr"]).reset_index(drop=True)

    own = prep(own_raw, sym)
    pf = []
    for k, r in peers.items():
        if k == sym:
            continue
        try:
            q = prep(closed(r), k)
            if len(q) > 300:
                pf.append(q)
        except Exception:
            pass
    info = {"n_pool": 1 + len(pf), "fund": bool(fund.get(sym) is not None)}
    return own, pf, info


def pooled_train(own, peers, last_idx, max_rows=POOL_MAX_ROWS):
    """Training rows whose labels were fully resolved by own bar `last_idx` (own coin + other coins)."""
    cut_t = own["t"].iloc[last_idx]
    parts = [own.iloc[:last_idx + 1].assign(own=1)]
    for q in peers:
        parts.append(q[q["t"] <= cut_t].assign(own=0))
    tr = pd.concat(parts, ignore_index=True).dropna(subset=FEATS + ["y_up", "y_dn", "fwd"])
    return tr.sort_values("t", kind="stable").tail(max_rows)


def fit_predictor(tr, hz, tfm, p, lite=False):
    """Fit on the first 80% (by time), calibrate probabilities (Platt) and set signal thresholds on the
    last 20%, separated by an embargo gap. Used by BOTH the backtest and the live prediction.
    lite=True uses phone-style numpy GBM stumps (much faster on weak CPUs)."""
    if len(tr) < 400 or tr["y_up"].nunique() < 2 or tr["y_dn"].nunique() < 2:
        return None
    ts = tr["t"].values
    t_split = ts[int(len(ts) * 0.8)]
    gap = (hz + EMBARGO) * tfm
    fit, cal = tr[tr["t"] <= t_split - gap], tr[tr["t"] > t_split]
    if len(fit) < 300 or len(cal) < 100 or fit["y_up"].nunique() < 2 or fit["y_dn"].nunique() < 2:
        return None
    m = fit_models(fit, lite=lite)
    ru, rd, _ = predict_models(m, cal[FEATS].values.astype(float))
    pl_u, pl_d = fit_platt(ru, cal["y_up"].values), fit_platt(rd, cal["y_dn"].values)
    own_c = cal[cal["own"] == 1]
    if len(own_c) >= 150:
        ou, od, _ = predict_models(m, own_c[FEATS].values.astype(float))
    else:
        ou, od = ru, rd
    own_all = tr[tr["own"] == 1]
    if len(own_all) < 100:
        own_all = tr
    return {"m": m, "pl_u": pl_u, "pl_d": pl_d,
            "thr_u": float(np.quantile(ou, 1 - p["top"])), "thr_d": float(np.quantile(od, 1 - p["top"])),
            "base_u": float(own_all["y_up"].mean()), "base_d": float(own_all["y_dn"].mean()),
            "n_train": int(len(tr))}


def predict_with(mp, X):
    ru, rd, er = predict_models(mp["m"], X)
    return ru, rd, er, apply_platt(mp["pl_u"], ru), apply_platt(mp["pl_d"], rd)


def walk_forward(df, peers, mode, p):
    """Retrain on the past only (all coins pooled, embargo, same fit/calibrate/threshold routine as live)."""
    n, hz, tfm = len(df), mode["hz"], TF_MS[mode["tf"]]
    pu, pdn, er, tu, td, cu, cd = (np.full(n, np.nan) for _ in range(7))
    for s in range(int(n * TRAIN_FRAC), n, mode["retrain"]):
        last_idx = s - 1 - hz - EMBARGO
        if last_idx < 300:
            continue
        mp = fit_predictor(pooled_train(df, peers, last_idx), hz, tfm, p)
        if mp is None:
            continue
        e = min(s + mode["retrain"], n)
        pu[s:e], pdn[s:e], er[s:e], cu[s:e], cd[s:e] = predict_with(mp, df.iloc[s:e][FEATS].values.astype(float))
        tu[s:e], td[s:e] = mp["thr_u"], mp["thr_d"]
    return pu, pdn, er, tu, td, cu, cd


def make_side(pu, pdn, er, tu, td, cu, cd, atr_pct, regime_ok, p):
    """+1 long, -1 short, 0 no trade.
    Each gate can be disabled from SETTINGS via p['f_*'] (default True = filter ON)."""
    atr_pct = np.asarray(atr_pct, dtype=float)
    tp_pct = p["tp"] * atr_pct * 100
    cost_atr = COST / (atr_pct * 100 + 1e-12)
    pbe = (p["sl"] + cost_atr) / (p["tp"] + p["sl"]) + p.get("ev_margin", EV_MARGIN)
    n = len(pu)
    base_ok = np.ones(n, dtype=bool)
    if p.get("f_regime", True):
        base_ok &= np.asarray(regime_ok) > 0.5
    if p.get("f_cost", True):
        base_ok &= tp_pct >= COST * p.get("tp_cost_x", 1.5)
    long_ok = base_ok & (np.asarray(pu) > np.asarray(pdn))
    short_ok = base_ok & (np.asarray(pdn) > np.asarray(pu))
    if p.get("f_top", True):
        long_ok = long_ok & (np.asarray(pu) >= np.asarray(tu))
        short_ok = short_ok & (np.asarray(pdn) >= np.asarray(td))
    if p.get("f_er", True):
        long_ok = long_ok & (np.asarray(er) > 0)
        short_ok = short_ok & (np.asarray(er) < 0)
    if p.get("f_ev", True):
        long_ok = long_ok & (np.asarray(cu) >= pbe)
        short_ok = short_ok & (np.asarray(cd) >= pbe)
    side = np.zeros(n, dtype=int)
    with np.errstate(invalid="ignore"):
        side[long_ok] = 1
        side[short_ok] = -1
    return side


def backtest(df, side, p, hz):
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    atr = df["atr"].values
    cap, eq, trades = START_CAP, [START_CAP], []
    pos, held, ent_i = 0, 0, 0
    entry = sl = tp = qty = 0.0
    for i in range(1, len(df)):
        if pos == 0 and side[i - 1] != 0:
            d = int(side[i - 1])
            entry = o[i] * (1 + SLIP * d)
            dist = p["sl"] * atr[i - 1]
            sl, tp = entry - d * dist, entry + d * p["tp"] * atr[i - 1]
            qty = min(cap * p["risk"] / dist, cap / entry)
            pos, held, ent_i = d, 0, i
        if pos != 0:
            held += 1
            px = None
            if pos == 1:
                if l[i] <= sl:
                    px = sl
                elif h[i] >= tp:
                    px = tp
            else:
                if h[i] >= sl:
                    px = sl
                elif l[i] <= tp:
                    px = tp
            if px is None and (held >= hz or i == len(df) - 1):
                px = c[i]
            if px is not None:
                px *= (1 - SLIP * pos)
                pnl = pos * qty * (px - entry) - qty * entry * FEE - qty * px * FEE
                cap += pnl
                trades.append((pos, pnl, ent_i))
                eq.append(cap)
                pos = 0
    return cap, trades, np.array(eq)


def trade_stats(trs):
    pn = np.array([x[1] for x in trs], dtype=float)
    if len(pn) == 0:
        return {"n": 0, "win": 0.0, "pf": None, "ret": 0.0}
    wins, losses = pn[pn > 0], pn[pn <= 0]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    return {"n": len(pn), "win": float((pn > 0).mean() * 100), "pf": float(pf), "ret": float(pn.sum() / START_CAP * 100)}


def _safe_auc(y, p):
    return auc_score(y, p) if len(y) > 30 and y.min() != y.max() else float("nan")


def run_backtest(raw, p, mode, sym=None, peers=None, fund=None):
    hz = mode["hz"]
    df, pf, info = build_frames(raw, mode, p, sym, peers, fund)
    if len(df) < 600:
        return {"err": "not enough data"}
    n = len(df)
    pu, pdn, er, tu, td, cu, cd = walk_forward(df, pf, mode, p)
    ok = (~np.isnan(pu)) & df["y_up"].notna().values & df["y_dn"].notna().values & df["fwd"].notna().values
    if ok.sum() < 200:
        return {"err": "not enough data"}
    idx = np.arange(n)
    split = int(np.where(ok)[0][int(ok.sum() * (1 - FINAL_FRAC))])
    dev, fin = ok & (idx < split), ok & (idx >= split)
    yu, yd = df["y_up"].values, df["y_dn"].values
    if yu[dev].min() == yu[dev].max() or yd[dev].min() == yd[dev].max():
        return {"err": "not enough data"}
    side = make_side(pu, pdn, er, tu, td, cu, cd, df["atr_pct"].values, df["regime_ok"].values, p)
    cap, tr, eq = backtest(df, side, p, hz)
    first = int(n * TRAIN_FRAC)
    try:
        ic = float(np.corrcoef(er[ok], df["fwd"].values[ok])[0, 1])
    except Exception:
        ic = 0.0
    blk = max(20, hz * 5)
    tr_dev, tr_fin = [t for t in tr if t[2] < split], [t for t in tr if t[2] >= split]
    sd_, sf_ = trade_stats(tr_dev), trade_stats(tr_fin)

    def brier(c, y, m):
        b = float(np.mean((c[m] - y[m]) ** 2))
        base = float(y[m].mean())
        return 1 - b / (base * (1 - base) + 1e-12)

    res = {"auc_up": auc_score(yu[dev], pu[dev]), "auc_dn": auc_score(yd[dev], pdn[dev]), "ic": ic,
           "auc_up_ci": auc_ci(yu[dev], pu[dev], block=blk), "auc_dn_ci": auc_ci(yd[dev], pdn[dev], block=blk),
           "auc_fin_up": _safe_auc(yu[fin], pu[fin]), "auc_fin_dn": _safe_auc(yd[fin], pdn[fin]),
           "brier_up": brier(cu, yu, dev), "brier_dn": brier(cd, yd, dev),
           "bh": (df["close"].iloc[-1] / df["close"].iloc[first] - 1) * 100,
           "n": len(tr), "ret": (cap / START_CAP - 1) * 100, "eq": eq,
           "n_dev": sd_["n"], "pf_dev": sd_["pf"], "ret_dev": sd_["ret"],
           "n_fin": sf_["n"], "ret_fin": sf_["ret"],
           "pool": info["n_pool"], "fund": info["fund"], "gbm": GBM_BACKEND}
    for name, sg_ in (("long", 1), ("short", -1)):
        pn = np.array([x[1] for x in tr if x[0] == sg_])
        res[name] = {"n": len(pn), "win": (pn > 0).mean() * 100 if len(pn) else 0.0,
                     "pnl": float(pn.sum()) if len(pn) else 0.0}
    if tr:
        pn = np.array([x[1] for x in tr])
        wins, losses = pn[pn > 0], pn[pn <= 0]
        res["pf"] = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
        pk = np.maximum.accumulate(eq)
        res["dd"] = ((eq - pk) / pk).min() * 100
    return res


def _fst(ok, gap, tol):
    """green = passes, yellow = missed by less than tol, red = clearly failed."""
    return "ok" if ok else ("near" if gap <= tol else "fail")


def _filter_report(side, ru, rd, er_, cu, cd, mp, p, atr_pct, tp_pct, rank, lo, hi):
    """Status of every signal filter for the stronger side. st: ok (green) / near (yellow) / fail (red)."""
    d = side if side else (1 if ru >= rd else -1)
    rk, thr = (ru, mp["thr_u"]) if d == 1 else (rd, mp["thr_d"])
    cc = cu if d == 1 else cd
    pbe = (p["sl"] + COST / (atr_pct * 100 + 1e-12)) / (p["tp"] + p["sl"]) + p.get("ev_margin", EV_MARGIN)
    need_t = COST * p.get("tp_cost_x", 1.5)
    out = []
    if np.isfinite(rank):
        inside = lo <= rank <= hi
        gap = max(lo - rank, rank - hi, 0.0)
        tag = " low" if rank < lo else (" high" if rank > hi else "")
        out.append({"k": "VOLATILITY", "v": f"{rank * 100:.0f}%{tag}", "need": f"{lo * 100:.0f}-{hi * 100:.0f}%",
                    "st": _fst(inside, gap, 0.06)})
    else:
        out.append({"k": "VOLATILITY", "v": "n/a", "need": f"{lo * 100:.0f}-{hi * 100:.0f}%", "st": "fail"})
    out.append({"k": "TARGET SIZE", "v": f"{tp_pct:.2f}%", "need": f">={need_t:.2f}%",
                "st": _fst(tp_pct >= need_t, (need_t - tp_pct) / need_t, 0.15)})
    out.append({"k": "CONFIDENCE", "v": f"{rk:.3f}", "need": f">={thr:.3f}",
                "st": _fst(rk >= thr, thr - rk, 0.03)})
    agree = (d == 1 and er_ > 0) or (d == -1 and er_ < 0)
    out.append({"k": "DIRECTION", "v": f"{er_ * 100:+.2f}%", "need": "match",
                "st": _fst(agree, abs(er_) * 100, 0.05)})
    out.append({"k": "WIN CHANCE", "v": f"{cc * 100:.0f}%", "need": f">={min(pbe, 1) * 100:.0f}%",
                "st": _fst(cc >= pbe, pbe - cc, 0.03), "n": cc * 100, "nn": min(pbe, 1) * 100})
    return {"side": d, "items": out, "atr": atr_pct * 100, "cost_atr": COST / (atr_pct * 100 + 1e-12)}


def predict_now(raw, p, mode, sym=None, peers=None, fund=None, cache=None, reuse=0, max_rows=None, share_tf=False, lite=False):
    """Train on all closed history (same routine as the backtest) and predict from the latest closed candle.
    max_rows: limit pooled training size (paper uses a smaller pool on weak hosts).
    share_tf: cache key ignores symbol so one train serves every coin on that timeframe (big speed-up).
    lite: phone-style GBM (numpy stumps) — required for usable paper latency on Render free."""
    hz, tfm = mode["hz"], TF_MS[mode["tf"]]
    own, pf, info = build_frames(raw, mode, p, sym, peers, fund)
    last_idx = len(own) - 2 - hz - EMBARGO
    if last_idx < 400:
        return {"err": "not enough data"}
    mp, ck = None, None
    last_t = int(own.iloc[-1]["t"])
    rows = int(max_rows) if max_rows else POOL_MAX_ROWS
    if cache is not None and reuse > 0:           # re-use a recently trained model (the fit is ~90% of the time)
        prof = tuple(sorted((k, round(float(v), 6)) for k, v in p.items() if isinstance(v, (int, float))))
        # share_tf: one model per (tf, profile) for all coins — correct enough for paper live scans
        ck = (mode["tf"], prof, rows, bool(lite)) if share_tf else (sym, mode["tf"], prof, rows, bool(lite))
        hit = cache.get(ck)
        if hit and 0 <= (last_t - hit[0]) // tfm <= reuse:
            mp = hit[1]
    if mp is None:
        mp = fit_predictor(pooled_train(own, pf, last_idx, max_rows=rows), hz, tfm, p, lite=lite)
        if mp is None:
            return {"err": "not enough data"}
        if ck is not None:
            cache[ck] = (last_t, mp)
            # keep cache from growing forever on long-running hosts
            if len(cache) > 40:
                for old in list(cache.keys())[:-30]:
                    cache.pop(old, None)
    last = own.iloc[-1]
    ru, rd, er_, cu, cd = predict_with(mp, last[FEATS].values.astype(float).reshape(1, -1))
    ru, rd, er_, cu, cd = float(ru[0]), float(rd[0]), float(er_[0]), float(cu[0]), float(cd[0])
    price, atr = float(last["close"]), float(last["atr"])
    atr_pct = float(last["atr_pct"])
    rank_now = float(last["atr_rank"]) if np.isfinite(last["atr_rank"]) else float("nan")
    reg_lo, reg_hi = p.get("reg_lo", REGIME_LO), p.get("reg_hi", REGIME_HI)
    reg = float(np.isfinite(rank_now) and reg_lo <= rank_now <= reg_hi)
    side = int(make_side(np.array([ru]), np.array([rd]), np.array([er_]), np.array([mp["thr_u"]]),
                         np.array([mp["thr_d"]]), np.array([cu]), np.array([cd]),
                         np.array([atr_pct]), np.array([reg]), p)[0])
    tp_pct = p["tp"] * atr_pct * 100
    reasons = []
    soft = False
    # Paper live (lite=True): if the strict ensemble filters yield NO TRADE, still allow a soft entry
    # when the calibrated side is at least a coin-flip and the expected-move is not strongly opposing.
    # This matches the "trades more often" feel of the Kivy paper tab on phone.
    if side == 0 and lite and p.get("f_soft", True):
        d = 1 if cu >= cd else -1
        cc = cu if d == 1 else cd
        margin = abs(float(cu) - float(cd))
        # Looser than before: web was stuck at 0 candidates while phone RSI bot traded often.
        er_ok = (d == 1 and er_ >= -0.004) or (d == -1 and er_ <= 0.004)
        ok_prob = cc >= 0.44 or (margin >= 0.02 and cc >= 0.40)
        if ok_prob and er_ok and tp_pct >= COST * 0.2:
            side = d
            soft = True
            reasons = ["soft paper entry (stronger calibrated side)"]
    fl = _filter_report(side, ru, rd, er_, cu, cd, mp, p, atr_pct, tp_pct, rank_now, reg_lo, reg_hi)
    if side == 0:
        d = 1 if ru >= rd else -1
        rk, thr = (ru, mp["thr_u"]) if d == 1 else (rd, mp["thr_d"])
        cc = cu if d == 1 else cd
        pbe = (p["sl"] + COST / (atr_pct * 100 + 1e-12)) / (p["tp"] + p["sl"]) + p.get("ev_margin", EV_MARGIN)
        if reg < 0.5:
            reasons.append("volatility is outside the normal range (too quiet or too wild)")
        if tp_pct < COST * p.get("tp_cost_x", 1.5):
            reasons.append(f"target distance {tp_pct:.2f}% is too small versus trading costs ({COST:.2f}%)")
        if rk < thr:
            reasons.append(f"model confidence is below the top {p['top'] * 100:.0f}% filter")
        if (d == 1 and er_ <= 0) or (d == -1 and er_ >= 0):
            reasons.append("expected move disagrees with the stronger side")
        if cc < pbe:
            reasons.append(f"calibrated win chance {cc * 100:.0f}% is below break-even {min(pbe, 1) * 100:.0f}%")
        if not reasons:
            reasons.append("signal conditions not met")
    return {"p_up": cu, "p_dn": cd, "raw_up": ru, "raw_dn": rd, "er": er_ * 100, "side": side, "price": price,
            "target": price * (1 + er_),
            "sl": price - side * p["sl"] * atr if side else None,
            "tp": price + side * p["tp"] * atr if side else None,
            "base_u": mp["base_u"], "base_d": mp["base_d"],
            "move": tp_pct, "risk": p["risk"], "t": int(last["t"]) + tfm,
            "reasons": reasons, "filters": fl, "pool": info["n_pool"], "fund": info["fund"],
            "gbm": ("lite" if lite else GBM_BACKEND), "soft": soft, "n_train": mp["n_train"]}


def fmt_price(v):
    return f"{v:,.2f}" if v >= 10 else f"{v:.4f}"


# ---- optional remote storage (Upstash Redis, free) so data survives Render restarts / deploys ----
_RURL = os.environ.get("UPSTASH_REDIS_REST_URL", "").strip().rstrip("/")
_RTOK = os.environ.get("UPSTASH_REDIS_REST_TOKEN", "").strip()
REMOTE = bool(_RURL and _RTOK)
_RHDR = {"Authorization": "Bearer " + _RTOK}
_pend, _plock, _rstate, _rlast = {}, threading.Lock(), {"thread": None, "err": ""}, {}


def _remote_get(name):
    r = requests.get(f"{_RURL}/get/lab:{name}", headers=_RHDR, timeout=10)
    r.raise_for_status()
    return r.json().get("result")          # None = key does not exist


def _remote_set(name, text):
    r = requests.post(f"{_RURL}/set/lab:{name}", data=text.encode("utf-8"), headers=_RHDR, timeout=15)
    r.raise_for_status()


def _remote_flush():
    with _plock:
        items = dict(_pend)
        _pend.clear()
    for k, v in items.items():
        try:
            _remote_set(k, v)
            _rlast[k] = v
            _rstate["err"] = ""
        except Exception as e:
            _rstate["err"] = f"{type(e).__name__}"
            with _plock:
                _pend.setdefault(k, v)             # retry later (unless a newer value was queued)


def _remote_loop():
    while True:
        time.sleep(3)
        _remote_flush()


def remote_status():
    return {"remote": REMOTE, "error": _rstate["err"], "queued": len(_pend)}


def load_json(name, default):
    if REMOTE:
        try:
            txt = _remote_get(name)
            if txt is not None:
                return json.loads(txt)
        except Exception:
            pass                                    # network problem: fall back to the local copy
    try:
        with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(name, obj):
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        path = os.path.join(DATA_DIR, name)
        text = json.dumps(obj, ensure_ascii=False)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            os.chmod(path, 0o600)           # owner-only (tokens are stored here)
        except Exception:
            pass
        if REMOTE and _rlast.get(name) != text:       # unchanged data is not re-uploaded (saves free-tier quota)
            with _plock:
                _pend[name] = text
                if _rstate["thread"] is None:
                    _rstate["thread"] = threading.Thread(target=_remote_loop, daemon=True, name="remote-save")
                    _rstate["thread"].start()
        return True
    except Exception:
        return False


def safe_err(e, token=""):
    """Error text with the secret token masked."""
    msg = f"{type(e).__name__}: {e}"
    return msg.replace(token, "<token>") if token else msg


class TelegramError(RuntimeError):
    """Telegram API error with HTTP status and optional retry_after (seconds)."""
    def __init__(self, msg, status=None, retry_after=None):
        super().__init__(msg)
        self.status = status
        self.retry_after = retry_after


def msg_ttl(mode):
    """A signal is useless after its horizon: expire queued messages accordingly."""
    return max(120, min(OUTBOX_TTL, mode["hz"] * TF_MS[mode["tf"]] / 1000))


def setup_data_dir(app):
    """Keep settings/history/tokens in the app-private folder; migrate old files once, then delete them."""
    global DATA_DIR
    try:
        new = os.path.join(app.user_data_dir, "lab_data")
        os.makedirs(new, exist_ok=True)
        probe = os.path.join(new, ".w")
        open(probe, "w").close()
        os.remove(probe)
    except Exception:
        return
    old, DATA_DIR = DATA_DIR, new
    try:
        if os.path.isdir(old) and os.path.abspath(old) != os.path.abspath(new):
            for name in os.listdir(old):
                src, dst = os.path.join(old, name), os.path.join(new, name)
                if os.path.isfile(src) and not os.path.exists(dst):
                    with open(src, "rb") as f:
                        data = f.read()
                    with open(dst, "wb") as f:
                        f.write(data)
                    if os.path.exists(dst) and os.path.getsize(dst) == len(data):
                        os.remove(src)
    except Exception:
        pass


def _tg_url(token, method):
    token = str(token or "").strip()
    if token.lower().startswith("bot"):
        token = token[3:]
    if not token:
        raise ValueError("Telegram bot token is empty")
    return f"https://api.telegram.org/bot{token}/{method}"


def tg_send(token, chat_id, text):
    token, chat_id = str(token or "").strip(), str(chat_id or "").strip()
    if not chat_id:
        raise ValueError("Telegram chat ID is empty")
    try:
        r = requests.post(_tg_url(token, "sendMessage"), json={"chat_id": chat_id, "text": str(text)}, timeout=(10, 30))
        try:
            j = r.json()
        except ValueError:
            r.raise_for_status()
            raise RuntimeError("Telegram returned non-JSON response")
        if r.status_code >= 400 or not j.get("ok"):
            desc = j.get("description", r.text[:300])
            retry = (j.get("parameters") or {}).get("retry_after")
            raise TelegramError(f"Telegram HTTP {r.status_code}: {desc}", r.status_code, retry)
        return True
    except requests.exceptions.Timeout as e:
        raise RuntimeError("Telegram timeout: check connectivity or proxy/VPN") from e
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError("Telegram connection error: check network or proxy/VPN") from e


def tg_find_chat_id(token):
    """Find the most recent chat that messaged the bot."""
    r = requests.get(_tg_url(token, "getUpdates"), timeout=(10, 30)).json()
    if not r.get("ok"):
        raise RuntimeError(r.get("description", "Telegram error"))
    cid = None
    for u in r.get("result", []):
        m = u.get("message") or u.get("edited_message") or u.get("channel_post") or {}
        if "chat" in m:
            cid = m["chat"].get("id", cid)
    return cid


def format_msg(s, mode, key, r):
    icon = {1: "🟢 LONG", -1: "🔴 SHORT", 0: "⚪ NO TRADE"}[r["side"]]
    when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(r["t"] / 1000))
    mv = r["move"]
    lines = ["📊 Pooya Crypto Lab",
             f"{s} | next {mode['name']} | risk: {key}",
             f"Signal: {icon}",
             f"P(long hits {mv:.2f}% target before stop): {r['p_up']*100:.1f}% (normal {r['base_u']*100:.0f}%)",
             f"P(short hits target before stop): {r['p_dn']*100:.1f}% (normal {r['base_d']*100:.0f}%)",
             f"Expected move: {r['er']:+.3f}% -> about {fmt_price(r['target'])} (now {fmt_price(r['price'])})"]
    if r["side"]:
        lines.append(f"Stop {fmt_price(r['sl'])} | Target {fmt_price(r['tp'])} | Risk {r['risk']*100:.1f}% of capital")
    elif r.get("reasons"):
        lines.append("Why no trade: " + "; ".join(r["reasons"][:2]))
    end = time.strftime("%Y-%m-%d %H:%M", time.gmtime((r["t"] + mode["hz"] * TF_MS[mode["tf"]]) / 1000))
    lines += [f"Data until {when} UTC", f"Prediction window ends {end} UTC",
              "Statistical estimate only, not financial advice."]
    return "\n".join(lines)


def make_entry(s, mode_key, mode, key, r):
    """Full prediction snapshot for HISTORY (time, coin, price, signal, reasons, levels)."""
    reasons = list(r.get("reasons") or [])
    if r.get("side") == 1:
        reasons = reasons or [
            f"calibrated long win {float(r.get('p_up') or 0)*100:.0f}% (base {float(r.get('base_u') or 0)*100:.0f}%)",
            f"expected move {float(r.get('er') or 0):+.3f}%",
            f"passed top-confidence + EV + regime filters",
        ]
    elif r.get("side") == -1:
        reasons = reasons or [
            f"calibrated short win {float(r.get('p_dn') or 0)*100:.0f}% (base {float(r.get('base_d') or 0)*100:.0f}%)",
            f"expected move {float(r.get('er') or 0):+.3f}%",
            f"passed top-confidence + EV + regime filters",
        ]
    return {
        "sym": s, "mode": mode_key, "name": mode["name"], "tf": mode["tf"], "hz": mode["hz"],
        "risk_key": key, "t": r["t"], "side": r["side"],
        "p_up": r.get("p_up"), "p_dn": r.get("p_dn"),
        "base_u": r.get("base_u"), "base_d": r.get("base_d"),
        "er": r.get("er"), "price": r.get("price"), "target": r.get("target"),
        "sl": r.get("sl"), "tp": r.get("tp"), "move": r.get("move"),
        "reasons": reasons,
        "pool": r.get("pool"), "fund": r.get("fund"), "gbm": r.get("gbm"),
        "n_train": r.get("n_train"),
        "ret": None, "win": None, "scored": False, "v": 20,
        "created": time.time(),
    }


def bot_score_label(score):
    """Short encouragement / punishment line for the bot's running score."""
    if score >= 40:
        return "🔥 On fire — keep paper-trading this setup"
    if score >= 15:
        return "👍 Solid streak — bot is earning trust"
    if score >= 5:
        return "🙂 Slightly ahead — still early"
    if score > -5:
        return "😐 Coin-flip zone — need more judged signals"
    if score > -20:
        return "😕 Cold patch — tighten filters or skip this TF"
    return "🥶 Underperforming — treat signals as noise for now"


def score_entry(e):
    """Points for one judged directional signal. 0 if not scorable."""
    if e.get("type") == "candle":
        side = e.get("side", 0)
        ret = e.get("ret")
        if side and ret is not None:
            return BOT_SCORE_HIT if side * ret > 0 else BOT_SCORE_MISS
        return 0
    side = e.get("side", 0)
    ret = e.get("ret")
    if not side or ret is None:
        return 0
    pts = BOT_SCORE_HIT if side * ret > 0 else BOT_SCORE_MISS
    if e.get("win") == 1:
        pts += BOT_SCORE_TRADE_WIN
    elif e.get("win") == 0:
        pts += BOT_SCORE_TRADE_LOSS
    return pts


def judge_entry(raw, e):
    """Actual price move (%) after the horizon ended; None while it is still running."""
    tfm = TF_MS[e["tf"]]
    open_t = e["t"] + (e["hz"] - 1) * tfm
    if open_t + tfm > int(time.time() * 1000):
        return None
    row = raw[raw["t"] == open_t]
    if row.empty:
        return None
    return float(row["close"].iloc[0] / e["price"] - 1) * 100


def judge_win(raw, e):
    """Did the signalled trade win under the same rules as the backtest (stop first, target, time exit)?
    1/0 when the horizon is over, None while running or when there was no trade."""
    side = e.get("side", 0)
    if not side or e.get("sl") is None or e.get("tp") is None or e.get("v") != 20:
        return None
    tfm, hz = TF_MS[e["tf"]], e["hz"]
    if e["t"] + hz * tfm > int(time.time() * 1000):
        return None
    rows = raw[(raw["t"] >= e["t"]) & (raw["t"] < e["t"] + hz * tfm)]
    if len(rows) < hz:
        return None
    entry = float(rows["open"].iloc[0])
    sd, td = abs(e["price"] - e["sl"]), abs(e["tp"] - e["price"])
    sl, tp = entry - side * sd, entry + side * td
    for _, b in rows.iterrows():
        if side == 1:
            if b["low"] <= sl:
                return 0
            if b["high"] >= tp:
                return 1
        else:
            if b["high"] >= sl:
                return 0
            if b["low"] <= tp:
                return 1
    return 1 if side * (float(rows["close"].iloc[-1]) - entry) / entry * 100 > COST else 0


CONSENSUS_TFS = ("1h", "4h", "1d")


def consensus_verdict(sides):
    """(side, kind). CONSENSUS = every timeframe agrees; LEAN = at least two agree and none is opposed."""
    n, longs, shorts = len(sides), sides.count(1), sides.count(-1)
    if n and longs == n:
        return 1, "CONSENSUS"
    if n and shorts == n:
        return -1, "CONSENSUS"
    if longs >= 2 and shorts == 0:
        return 1, "LEAN"
    if shorts >= 2 and longs == 0:
        return -1, "LEAN"
    return 0, "NONE"


