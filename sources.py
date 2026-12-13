"""Market-data sources: where candles and live prices come from.

Every source returns candles in the same Binance-style row layout, so the rest of the program does not care which
exchange is selected:  [open_ms, open, high, low, close, volume, close_ms, quote_vol, trades, taker_buy_volume].

Sources
  binance   data-api.binance.vision / api.binance.com   (default, has real taker-buy volume)
  kucoin    api.kucoin.com
  nobitex   api.nobitex.ir   (Iranian, TradingView-style UDF history)
  wallex    api.wallex.ir    (Iranian, TradingView-style UDF history)
  tabdeal   api1.tabdeal.org (Iranian, Binance-style API - URL may need adjusting, see CUSTOM)
  custom    any Binance-compatible API: you give the URL prefix that ends right before /klines
  cmc       CoinMarketCap: live PRICE only (needs a free API key; it has no candles on the free plan)

Only USDT pairs are used. Candles of different sources are never mixed in one cached series.
"""
import time, json, threading, logging, ipaddress
from urllib.parse import urlparse
import requests

log = logging.getLogger("sources")

TF_S = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "12h": 43200, "1d": 86400, "1w": 604800}
CFG = {"source": "binance", "price_source": "same", "fallback": True, "cmc_key": "", "custom_url": ""}

LIST = [   # what the SETTINGS page shows
    {"id": "binance", "label": "Binance", "candles": True, "price": True,
     "note": "Default. Real taker-buy volume (best for this model)."},
    {"id": "kucoin", "label": "KuCoin", "candles": True, "price": True, "note": "Global exchange."},
    {"id": "nobitex", "label": "Nobitex (Iran)", "candles": True, "price": True, "note": "USDT markets. Press TEST first."},
    {"id": "wallex", "label": "Wallex (Iran)", "candles": True, "price": True, "note": "USDT markets. Press TEST first."},
    {"id": "tabdeal", "label": "Tabdeal (Iran)", "candles": True, "price": True,
     "note": "Binance-style API. If TEST fails use CUSTOM with the right URL."},
    {"id": "custom", "label": "Custom (Binance-compatible URL)", "candles": True, "price": True,
     "note": "URL prefix before /klines, for example https://api1.tabdeal.org/r/api/v1"},
    {"id": "cmc", "label": "CoinMarketCap", "candles": False, "price": True,
     "note": "Price only, needs an API key. Free plan = few calls, so prices are cached for 2 minutes."}]
CANDLE_SOURCES = [s["id"] for s in LIST if s["candles"]]
PRICE_ORDER = ["binance", "kucoin", "nobitex", "wallex", "tabdeal", "custom", "cmc"]

MIN_GAP = {"binance": 0.12, "kucoin": 0.15, "nobitex": 0.5, "wallex": 0.35, "tabdeal": 0.3, "custom": 0.25, "cmc": 1.0}
_tlock, _next = threading.Lock(), {}


def configure(cfg):
    """Apply saved settings (unknown / invalid values are ignored)."""
    c = dict(CFG)
    for k in CFG:
        if k in (cfg or {}):
            c[k] = cfg[k]
    if c["source"] not in CANDLE_SOURCES:
        c["source"] = "binance"
    if c["price_source"] != "same" and c["price_source"] not in PRICE_ORDER:
        c["price_source"] = "same"
    c["fallback"] = bool(c["fallback"])
    c["cmc_key"] = str(c.get("cmc_key") or "").strip()
    c["custom_url"] = str(c.get("custom_url") or "").strip().rstrip("/")
    CFG.update(c)


def valid_custom_url(u):
    """http(s) only, and never a local / private address (the server must not be steered into its own network)."""
    try:
        p = urlparse(u)
        if p.scheme not in ("http", "https") or not p.hostname:
            return False
        h = p.hostname.lower()
        if h == "localhost" or h.endswith(".local") or h.endswith(".internal"):
            return False
        try:
            ip = ipaddress.ip_address(h)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
        except ValueError:
            pass
        return True
    except Exception:
        return False


def _wait(src):
    """Global request pacing per source (many threads share one limit)."""
    gap = MIN_GAP.get(src, 0.25)
    with _tlock:
        now = time.monotonic()
        t = max(now, _next.get(src, 0.0))
        _next[src] = t + gap
    if t > now:
        time.sleep(t - now)


def _get(src, url, params=None, headers=None, timeout=15):
    _wait(src)
    r = requests.get(url, params=params, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _pair(sym, sep=""):
    return sym.replace("/", sep)


def _std(rows, tf):
    """[t, o, h, l, c, v] -> Binance-style row (taker-buy volume is unknown: neutral 50%)."""
    ms = TF_S[tf] * 1000
    return [[int(t), float(o), float(h), float(l), float(c), float(v), int(t) + ms - 1, 0.0, 0, float(v) * 0.5]
            for t, o, h, l, c, v in rows]


def _paged(win_fn, tf, start_ms, limit, win=500, alive=None):
    """Sources that answer per time window: walk the windows and return <= limit ascending rows
    (from start_ms on; or the latest `limit` candles when start_ms is None)."""
    tfm = TF_S[tf] * 1000
    now = int(time.time() * 1000)
    latest = start_ms is None
    lo = now - limit * tfm if latest else int(start_ms)
    out, a, it = {}, lo, 0
    while a <= now and it < 80:
        if alive and not alive():
            raise SwitchedAway("source changed")
        b = min(a + win * tfm, now + tfm)
        for r in win_fn(a, b):
            if r[0] >= lo:
                out[int(r[0])] = r
        a, it = b, it + 1
        if not latest and len(out) >= limit:
            break
    rows = [out[k] for k in sorted(out)]
    return rows[-limit:] if latest else rows[:limit]


# ---------------- Binance and Binance-compatible APIs ----------------
BINANCE_BASES = ["https://data-api.binance.vision", "https://api.binance.com"]


def _bn_klines(base_list, src, path, sym, tf, start_ms, limit):
    params = {"symbol": _pair(sym), "interval": tf, "limit": limit}
    if start_ms is not None:
        params["startTime"] = int(start_ms)
    err = None
    for base in base_list:
        try:
            return _get(src, base + path, params, timeout=20)
        except Exception as e:
            err = e
    raise err


def _bn_prices(base_list, src, path, syms):
    err = None
    for base in base_list:
        try:
            if len(syms) > 1 and path.startswith("/api/v3"):        # ONE request for all coins
                j = _get(src, base + path, {"symbols": json.dumps([_pair(s) for s in syms], separators=(",", ":"))}, timeout=10)
            else:
                j = [_get(src, base + path, {"symbol": _pair(s)}, timeout=10) for s in syms]
            m = {x["symbol"]: float(x["price"]) for x in (j if isinstance(j, list) else [j])}
            return {s: m[_pair(s)] for s in syms if _pair(s) in m}
        except Exception as e:
            err = e
    raise err


# ---------------- KuCoin ----------------
KU_TYPES = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1hour", "4h": "4hour",
            "12h": "12hour", "1d": "1day", "1w": "1week"}


def _ku_window(sym, tf):
    def fn(a, b):
        j = _get("kucoin", "https://api.kucoin.com/api/v1/market/candles",
                 {"symbol": _pair(sym, "-"), "type": KU_TYPES[tf], "startAt": a // 1000, "endAt": b // 1000})
        if str(j.get("code")) != "200000":
            raise RuntimeError("KuCoin: " + str(j.get("msg") or j.get("code")))
        # row = [time(s), open, close, high, low, volume, turnover]
        return [[int(r[0]) * 1000, r[1], r[3], r[4], r[2], r[5]] for r in (j.get("data") or [])]
    return fn


def _ku_prices(syms):
    out = {}
    for s in syms:
        j = _get("kucoin", "https://api.kucoin.com/api/v1/market/orderbook/level1", {"symbol": _pair(s, "-")}, timeout=10)
        out[s] = float(j["data"]["price"])
    return out


# ---------------- TradingView-style UDF history (Nobitex, Wallex) ----------------
UDF_URL = {"nobitex": "https://api.nobitex.ir/market/udf/history", "wallex": "https://api.wallex.ir/v1/udf/history"}
UDF_RES = {"1m": "1", "5m": "5", "15m": "15", "30m": "30", "1h": "60", "4h": "240", "12h": "720", "1d": "D"}


def _udf_window(src, sym, tf):
    def fn(a, b):
        j = _get(src, UDF_URL[src], {"symbol": _pair(sym), "resolution": UDF_RES[tf], "from": a // 1000, "to": b // 1000})
        if j.get("s") == "no_data":
            return []
        if j.get("s") != "ok":
            raise RuntimeError(f"{src}: {j.get('errmsg') or j.get('s') or 'bad answer'}")
        v = j.get("v") or [0.0] * len(j["t"])
        return [[int(t) * 1000, o, h, l, c, vv] for t, o, h, l, c, vv in zip(j["t"], j["o"], j["h"], j["l"], j["c"], v)]
    return fn


def _udf_last_close(src, syms):
    out = {}
    for s in syms:
        rows = _udf_window(src, s, "1m")(int(time.time() * 1000) - 600000, int(time.time() * 1000) + 60000)
        if rows:
            out[s] = float(rows[-1][4])
    return out


def _nobitex_prices(syms):
    try:
        coins = [s.split("/")[0].lower() for s in syms]
        j = _get("nobitex", "https://api.nobitex.ir/market/stats", {"srcCurrency": ",".join(coins), "dstCurrency": "usdt"}, timeout=10)
        st = j.get("stats") or {}
        out = {s: float(st[f"{s.split('/')[0].lower()}-usdt"]["latest"]) for s in syms if f"{s.split('/')[0].lower()}-usdt" in st}
        if out:
            return out
    except Exception:
        pass
    return _udf_last_close("nobitex", syms)


def _wallex_prices(syms):
    try:
        j = _get("wallex", "https://api.wallex.ir/v1/markets", timeout=10)
        sy = (j.get("result") or {}).get("symbols") or {}
        out = {s: float(sy[_pair(s)]["stats"]["lastPrice"]) for s in syms if _pair(s) in sy and sy[_pair(s)].get("stats")}
        if out:
            return out
    except Exception:
        pass
    return _udf_last_close("wallex", syms)


# ---------------- CoinMarketCap (price only) ----------------
def _cmc_prices(syms):
    if not CFG["cmc_key"]:
        raise RuntimeError("CoinMarketCap: no API key saved")
    coins = [s.split("/")[0] for s in syms]
    j = _get("cmc", "https://pro-api.coinmarketcap.com/v2/cryptocurrency/quotes/latest",
             {"symbol": ",".join(coins), "convert": "USD"},
             {"X-CMC_PRO_API_KEY": CFG["cmc_key"], "Accept": "application/json"}, timeout=12)
    out = {}
    for s, c in zip(syms, coins):
        v = (j.get("data") or {}).get(c)
        if isinstance(v, list):
            v = v[0] if v else None
        if v:
            out[s] = float(v["quote"]["USD"]["price"])
    return out


# ---------------- candles ----------------
def active_peek():
    return _H["active"] or CFG["source"]


def _custom_base():
    u = CFG["custom_url"]
    if not u or not valid_custom_url(u):
        raise RuntimeError("Custom source: set a valid http(s) URL prefix in SETTINGS")
    return u


def _klines_one(src, sym, tf, start_ms, limit):
    gen0 = _H["gen"]
    alive = lambda: _H["gen"] == gen0
    if src == "binance":
        return _bn_klines(BINANCE_BASES, "binance", "/api/v3/klines", sym, tf, start_ms, limit)
    if src in ("tabdeal", "custom"):
        base = "https://api1.tabdeal.org/r/api/v1" if src == "tabdeal" else _custom_base()
        b = _bn_klines([base], src, "/klines", sym, tf, start_ms, limit)
        return [r if len(r) > 9 else list(r) + [0.0] * (10 - len(r)) for r in b]
    if tf not in TF_S:
        raise ValueError(f"{src} has no {tf} candles")
    if src == "kucoin":
        if tf not in KU_TYPES:
            raise ValueError(f"kucoin has no {tf} candles")
        return _std(_paged(_ku_window(sym, tf), tf, start_ms, limit, win=1000, alive=alive), tf)
    if src in UDF_URL:
        if tf not in UDF_RES:
            raise ValueError(f"{src} has no {tf} candles")
        return _std(_paged(_udf_window(src, sym, tf), tf, start_ms, limit, win=500, alive=alive), tf)
    raise ValueError("source has no candles: " + str(src))


# ---- automatic fail-over for candles ----
# If the chosen source keeps failing, the next working source takes over for RETRY_S seconds, then the chosen one is
# tried again. Series of different sources live in different cache files, so nothing is ever mixed.
CANDLE_ORDER = ["binance", "kucoin", "nobitex", "wallex", "tabdeal"]
FAILS_TO_SWITCH, RETRY_S = 3, 600
_H = {"active": None, "until": 0.0, "fails": 0, "log": [], "busy": False, "gen": 0}


class SwitchedAway(Exception):
    """The source was changed while a long download was running: stop quietly."""
_hl = threading.Lock()
ON_SWITCH = None            # app.py sets a function(old, new) that clears memory caches and reloads the candles


def _note(msg):
    _H["log"] = (_H["log"] + [time.strftime("%H:%M:%S") + " " + msg])[-8:]
    log.warning("sources: %s", msg)


def active():
    """The source candles come from right now (the chosen one, or a stand-in while it is down)."""
    back = None
    with _hl:
        if _H["active"] and time.time() >= _H["until"]:
            back, _H["active"], _H["fails"] = _H["active"], None, FAILS_TO_SWITCH - 1   # one failure = switch again
            _H["gen"] += 1
            _note(f"trying {CFG['source']} again")
        src = _H["active"] or CFG["source"]
    if back and ON_SWITCH:
        try:
            ON_SWITCH(back, CFG["source"])
        except Exception:
            pass
    return src


def health():
    with _hl:
        return {"active": _H["active"] or CFG["source"], "standin": bool(_H["active"]),
                "until": int(_H["until"]) if _H["active"] else 0, "log": list(_H["log"])}


def reset_health():
    with _hl:
        _H.update(active=None, until=0.0, fails=0)
        _H["gen"] += 1


def _failover(failed):
    """Pick the next source that really gives candles. Returns its id or None."""
    for cand in CANDLE_ORDER + (["custom"] if CFG["custom_url"] else []):
        if cand == failed or cand == CFG["source"] and failed != CFG["source"]:
            continue
        try:
            rows = _klines_one(cand, "BTC/USDT", "1h", None, 3)
            if rows:
                return cand
        except Exception:
            continue
    return None


def slow_failover(reason):
    """Called when downloads work but are far too slow: move to the next source that answers. Returns it or None."""
    with _hl:
        src = _H["active"] or CFG["source"]
        if _H["busy"] or not CFG["fallback"]:
            return None
        _H["busy"] = True
    try:
        nxt = _failover(src)
        with _hl:
            if nxt:
                _H.update(active=nxt, until=time.time() + RETRY_S, fails=0)
                _H["gen"] += 1
                _note(f"{src} is too slow ({reason}) - using {nxt} for {RETRY_S // 60} min")
            else:
                _note(f"{src} is too slow ({reason}) and no other source works")
    finally:
        _H["busy"] = False
    if nxt and ON_SWITCH:
        try:
            ON_SWITCH(src, nxt)
        except Exception:
            pass
    return nxt


def klines(sym, tf, start_ms=None, limit=1000, fallback=False):
    """Binance-style rows (ascending) from the active source. After a few failures in a row the next working source
    takes over (this call still raises, the next ones use the new source). fallback=True (display only!) lets Binance
    answer when the source cannot, e.g. weekly candles on a source that does not have them."""
    src = active()
    try:
        rows = _klines_one(src, sym, tf, start_ms, limit)
        _H["fails"] = 0
        return rows
    except Exception as e:
        switch = None
        if isinstance(e, SwitchedAway):
            raise
        if CFG["fallback"] and not isinstance(e, ValueError):         # ValueError = "this source has no such timeframe"
            with _hl:
                _H["fails"] += 1
                go = _H["fails"] >= FAILS_TO_SWITCH and not _H["busy"]
                if go:
                    _H["busy"] = True
            if go:
                try:
                    nxt = _failover(src)
                    with _hl:
                        _H["fails"] = 0
                        if nxt:
                            _H["active"], _H["until"] = nxt, time.time() + RETRY_S
                            _H["gen"] += 1
                            _note(f"{src} is not answering ({type(e).__name__}) - using {nxt} for {RETRY_S // 60} min")
                            switch = nxt
                        else:
                            _note(f"{src} is not answering and no other source works")
                finally:
                    _H["busy"] = False
        if switch and ON_SWITCH:
            try:
                ON_SWITCH(src, switch)
            except Exception:
                pass
        if fallback and src != "binance":
            return _klines_one("binance", sym, tf, start_ms, limit)
        raise


# ---------------- prices ----------------
_pc, _plock = {}, threading.Lock()
PRICE_TTL = {"cmc": 120.0}


def _prices_one(src, syms):
    if src == "binance":
        return _bn_prices(BINANCE_BASES, "binance", "/api/v3/ticker/price", syms)
    if src in ("tabdeal", "custom"):
        base = "https://api1.tabdeal.org/r/api/v1" if src == "tabdeal" else _custom_base()
        try:
            return _bn_prices([base], src, "/ticker/price", syms)
        except Exception:
            out = {}
            for s in syms:
                b = _bn_klines([base], src, "/klines", s, "1m", None, 2)
                out[s] = float(b[-1][4])
            return out
    if src == "kucoin":
        return _ku_prices(syms)
    if src == "nobitex":
        return _nobitex_prices(syms)
    if src == "wallex":
        return _wallex_prices(syms)
    if src == "cmc":
        return _cmc_prices(syms)
    raise ValueError("unknown source " + str(src))


def _cached_prices(src, syms):
    ttl = PRICE_TTL.get(src, 0.0)
    now = time.time()
    if ttl:
        with _plock:
            hit = {s: _pc[(src, s)][1] for s in syms if (src, s) in _pc and now - _pc[(src, s)][0] < ttl}
        if len(hit) == len(syms):
            return hit
    out = _prices_one(src, syms)
    if ttl:
        with _plock:
            for s, p in out.items():
                _pc[(src, s)] = (now, p)
    return out


def price_chain():
    first = CFG["source"] if CFG["price_source"] == "same" else CFG["price_source"]
    chain = [first]
    if CFG["fallback"]:
        chain += [s for s in PRICE_ORDER if s != first and s != "custom" and not (s == "cmc" and not CFG["cmc_key"])]
    return chain


def prices(syms):
    """{symbol: last price} for several coins with as few requests as possible. Raises if nothing answered."""
    need, out, err = list(syms), {}, None
    for src in price_chain():
        if not need:
            break
        try:
            got = _cached_prices(src, need)
            out.update({s: p for s, p in got.items() if p and p > 0})
            need = [s for s in syms if s not in out]
        except Exception as e:
            err = e
    if not out:
        raise err or RuntimeError("no price source answered")
    return out


def price(sym):
    p = prices([sym])
    if sym not in p:
        raise RuntimeError("no price for " + sym)
    return p[sym]


# ---------------- connection test (SETTINGS -> TEST) ----------------
def test(src, sym="BTC/USDT"):
    """Try ONE source on its own (no fallback) and report what happened."""
    res = {"source": src, "ok": True, "errors": [], "price": None, "candles": None, "last": None, "ms": {}}
    t0 = time.time()
    try:
        res["price"] = _prices_one(src, [sym]).get(sym)
        if res["price"] is None:
            raise RuntimeError("answered without a BTC price")
    except Exception as e:
        res["ok"] = False
        res["errors"].append("price: " + f"{type(e).__name__}: {str(e)[:120]}")
    res["ms"]["price"] = int((time.time() - t0) * 1000)
    if src != "cmc":
        t0 = time.time()
        try:
            rows = _klines_one(src, sym, "1h", None, 5)
            res["candles"] = len(rows)
            if not rows:
                raise RuntimeError("no candles came back")
            res["last"] = int(rows[-1][0])
            res["aligned"] = all(int(r[0]) % 3600000 == 0 for r in rows)
        except Exception as e:
            res["ok"] = False
            res["errors"].append("candles: " + f"{type(e).__name__}: {str(e)[:120]}")
        res["ms"]["candles"] = int((time.time() - t0) * 1000)
    return res
