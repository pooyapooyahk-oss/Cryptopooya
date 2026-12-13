"""Pooya Crypto Lab - web server (PREDICT, CANDLES, HISTORY, SETTINGS, SENTIMENT, LIVE, PAPER tabs).
All maths lives in core.py (the original app's logic, unchanged). This file only exposes it over HTTP
and keeps the background workers (data, paper trading, Telegram, news, history evaluation) alive 24/7."""
import os, math, time, uuid, json, threading, logging
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import sources
from flask import Flask, jsonify, request, send_from_directory, Response
import core
import news as N
from notifier import Notifier
from paper_web import PaperRunner
from paper_engine import PaperAccount
from core import (SYMBOLS, MODES, PROFILES, TF_DAYS, TF_MS, N_CANDLES, CONSENSUS_TFS, MIN_TRADES, HISTORY_CAP,
                  fetch_data, fetch_recent, update_data, fetch_funding, has_cache, predict_now, run_backtest,
                  consensus_verdict, make_entry, load_json, save_json, span_short,
                  fetch_klines_custom, candle_end_ms, detect_candle_pattern, analyze_candle_heuristic,
                  CANDLE_TIMEFRAMES, CANDLE_FORECAST_N, HISTORY_SHOWN, OUTBOX_TTL, format_msg, msg_ttl, score_entry,
                  judge_entry, judge_win, bot_score_label, wilson, fmt_price, tg_send, safe_err, _frame)

app = Flask(__name__, static_folder="static")
log = logging.getLogger("lab")
PASSWORD = os.environ.get("APP_PASSWORD", "")          # set it! empty = open to everybody

DATA, FUND, LOCK = {}, {}, threading.RLock()
JOBS, JOBS_LOCK = {}, threading.Lock()
HIST = load_json("history.json", [])
HIST = HIST if isinstance(HIST, list) else []
LAST = {}                                                  # last PREDICT result (for TRADE LAST)
SRC_FILE = "source.json"
sources.configure(load_json(SRC_FILE, {}))                 # candle / price source chosen in SETTINGS
UCACHE = {}                                                # trained models re-used by manual PREDICT within one bar
USER, USER_LOCK = {"n": 0}, threading.Lock()               # > 0 while the person runs PREDICT / BACKTEST / CONSENSUS
WARM = {"state": "idle", "done": 0, "total": 0, "t0": 0.0, "secs": 0.0, "source": "", "errors": []}
WARM_LOCK = threading.Lock()
KEYLOCKS = {}
_TL = threading.local()


def record(sym, tf, mode, key, r):
    """Same history entry the app writes after a prediction (+ AUTO-SEND to Telegram when enabled)."""
    with HIST_LOCK:
        dup = any(e.get("sym") == sym and e.get("mode") == tf and e.get("risk_key") == key and e.get("t") == r["t"] for e in HIST)
        if not dup:
            HIST.append(make_entry(sym, tf, mode, key, r))
            del HIST[:-HISTORY_CAP]
            save_json("history.json", HIST)
    try:
        tg_auto(sym, tf, mode, key, r)
    except Exception:
        log.exception("telegram auto-send")


@app.before_request
def _auth():
    if not PASSWORD or request.path == "/health":
        return None
    a = request.authorization
    if a and a.password == PASSWORD:
        return None
    return Response("Login", 401, {"WWW-Authenticate": 'Basic realm="Pooya Crypto Lab"'})


def clean(o):
    """numpy / nan / inf -> JSON-safe."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        o = float(o)
        return "inf" if o == math.inf else None if (o != o or o == -math.inf) else o
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dget(k):
    with LOCK:
        return DATA.get(k)


def dset(k, v):
    with LOCK:
        DATA[k] = v


def peers(tf):
    with LOCK:
        return {t: DATA[(t, tf)] for t in SYMBOLS if (t, tf) in DATA}


def klock(k):
    with LOCK:
        return KEYLOCKS.setdefault(k, threading.Lock())


def ensure(sym, tf, force=False):
    """Full history for (sym, tf); downloads once (one download per series even when several threads ask), then served from memory."""
    raw = dget((sym, tf))
    if raw is None or force:
        with klock((sym, tf)):
            raw = None if force else dget((sym, tf))
            if raw is None:
                raw = fetch_data(sym, tf, TF_DAYS[tf], force)
                dset((sym, tf), raw)
    return raw


def refresh(sym, tf):
    """Download (first time) and bring (sym, tf) up to the latest candle. Safe to call from many threads."""
    with klock((sym, tf)):
        raw = dget((sym, tf))
        if raw is None:
            raw = fetch_data(sym, tf, TF_DAYS[tf])
        dset((sym, tf), update_data(sym, tf, raw))


def _fund_one(t):
    if t not in FUND:
        try:
            fd = fetch_funding(t)
            if fd is not None:
                FUND[t] = fd
        except Exception:
            pass


def ensure_peers(tf):
    """All coins of one timeframe, downloaded at the same time (was one after the other)."""
    def one(t):
        try:
            ensure(t, tf)
        except Exception as e:
            log.warning("peer %s %s: %s", t, tf, e)
    with ThreadPoolExecutor(max_workers=len(SYMBOLS)) as ex:
        list(ex.map(one, SYMBOLS))
        list(ex.map(_fund_one, SYMBOLS))


def progress(text):
    """Status line the page shows while a job runs (only from the job's own thread)."""
    jid = getattr(_TL, "jid", None)
    if jid:
        with JOBS_LOCK:
            if jid in JOBS:
                JOBS[jid]["msg"] = text


def warm_tfs():
    cfg = PAPER.paper.cfg
    tfs = ["1h"] + (list(cfg.get("auto_tfs") or []) if cfg.get("tf") == "auto" else [cfg.get("tf")])
    return [t for i, t in enumerate(tfs) if t in MODES and t not in tfs[:i]]


def warmup():
    """At start (and after a source change): load every coin's candles for the timeframes the bot uses, all together,
    plus one bulk price request. After this PREDICT and the bot find everything ready in memory."""
    with WARM_LOCK:
        if WARM["state"] == "running":
            return
        tfs = warm_tfs()
        WARM.update(state="running", done=0, total=len(tfs) * len(SYMBOLS), t0=time.time(), secs=0.0,
                    source=sources.active(), errors=[])
    keys = [(s, tf) for tf in tfs for s in SYMBOLS]

    def watch():                                              # a source that answers but crawls is as bad as a dead one
        t0 = WARM["t0"]
        while WARM["state"] == "running" and WARM["t0"] == t0:
            time.sleep(5)
            el, frac = time.time() - t0, WARM["done"] / max(1, WARM["total"])
            if (el >= 60 and frac < 0.25) or (el >= 120 and frac < 0.6) or (el >= 240 and frac < 1):
                sources.slow_failover(f"{WARM['done']}/{WARM['total']} series after {el:.0f}s")
                return
    threading.Thread(target=watch, daemon=True, name="warmwatch").start()

    def one(k):
        try:
            refresh(*k)
        except Exception as e:
            WARM["errors"].append(f"{k[0].split('/')[0]} {k[1]}: {type(e).__name__}")
        finally:
            WARM["done"] += 1
    try:
        with ThreadPoolExecutor(max_workers=len(SYMBOLS)) as ex:
            list(ex.map(one, keys))
            list(ex.map(_fund_one, SYMBOLS))
        try:
            sources.prices(SYMBOLS)
        except Exception as e:
            WARM["errors"].append("price: " + type(e).__name__)
    finally:
        WARM["secs"] = round(time.time() - WARM["t0"], 1)
        WARM["state"] = "done" if not WARM["errors"] else "done_with_errors"


def grade(r):
    """Same strict grade as the app (_grade)."""
    best = "up" if r["auc_up"] >= r["auc_dn"] else "dn"
    auc, lo = r["auc_" + best], r["auc_" + best + "_ci"][0]
    if auc != auc or auc < 0.52 or (lo == lo and lo <= 0.5):
        return "NO EDGE", "red"
    pf = r.get("pf_dev") or 0.0
    strict = (auc >= 0.55 and lo == lo and lo > 0.51 and r.get("n_dev", 0) >= MIN_TRADES and pf >= 1.1
              and r.get("ret_dev", 0) > 0 and (r.get("n_fin", 0) < 5 or r.get("ret_fin", 0) >= 0))
    return ("PROMISING", "green") if strict else ("WEAK EDGE", "amber")


def job(fn):
    """Run fn in a thread; the page polls /api/job/<id>."""
    jid = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[jid] = {"state": "running", "t": time.time(), "msg": "starting"}
        for k in [k for k, v in JOBS.items() if time.time() - v["t"] > 3600]:
            JOBS.pop(k, None)

    def run():
        _TL.jid = jid
        with USER_LOCK:
            USER["n"] += 1                                  # the paper bot steps aside while this runs
        try:
            out = {"state": "done", "result": clean(fn())}
        except Exception as e:
            log.exception("job failed")
            out = {"state": "error", "error": f"{type(e).__name__}: {e}"}
        finally:
            with USER_LOCK:
                USER["n"] -= 1
        with JOBS_LOCK:
            JOBS[jid].update(out)
    threading.Thread(target=run, daemon=True).start()
    return jsonify(id=jid)


def args(body):
    sym = body.get("sym", SYMBOLS[0])
    tf = body.get("tf", "1h")
    key = body.get("risk", "mid")
    if sym not in SYMBOLS or tf not in MODES or key not in PROFILES:
        raise ValueError("bad sym/tf/risk")
    return sym, tf, key


@app.get("/")
def index():
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.join(here, "static"), here):      # works even if index.html was uploaded flat
        if os.path.exists(os.path.join(d, "index.html")):
            return send_from_directory(d, "index.html")
    return "index.html not found next to app.py", 404


@app.get("/health")
def health():
    return jsonify(ok=True, loaded=len(DATA), t=int(time.time()))


@app.get("/api/warm")
def warm_state():
    w = dict(WARM)
    if w["state"] == "running":
        w["secs"] = round(time.time() - w["t0"], 1)
    hh = sources.health()
    w["standin"], w["primary"] = hh["standin"], sources.CFG["source"]
    return jsonify(w)


def _on_switch(old, new):
    """Candles now come from another source: forget what is in memory and reload (cache files are per source)."""
    def go():
        with LOCK:
            DATA.clear()
        UCACHE.clear()
        PAPER._mcache.clear()
        for _ in range(120):                                  # wait for a running warm-up, then start a fresh one
            if WARM["state"] != "running":
                break
            time.sleep(1)
        warmup()
    threading.Thread(target=go, daemon=True, name="failover").start()


sources.ON_SWITCH = _on_switch


def source_public():
    c = sources.CFG
    return {"source": c["source"], "price_source": c["price_source"], "fallback": c["fallback"],
            "custom_url": c["custom_url"], "has_cmc_key": bool(c["cmc_key"]),
            "cmc_hint": ("..." + c["cmc_key"][-4:]) if len(c["cmc_key"]) > 8 else "",
            "list": sources.LIST, "warm": dict(WARM), "health": sources.health()}


@app.get("/api/source")
def source_get():
    return jsonify(source_public())


@app.post("/api/source")
def source_save():
    b = request.get_json(force=True) or {}
    old = dict(sources.CFG)
    new = dict(old)
    if "source" in b:
        if b["source"] not in sources.CANDLE_SOURCES:
            return jsonify(error="this source cannot give candles"), 400
        new["source"] = b["source"]
    if "price_source" in b:
        if b["price_source"] != "same" and b["price_source"] not in sources.PRICE_ORDER:
            return jsonify(error="unknown price source"), 400
        new["price_source"] = b["price_source"]
    if "fallback" in b:
        new["fallback"] = bool(b["fallback"])
    if str(b.get("cmc_key") or "").strip():                 # empty = keep the saved key
        new["cmc_key"] = str(b["cmc_key"]).strip()
    if "custom_url" in b:
        u = str(b["custom_url"] or "").strip().rstrip("/")
        if u and not sources.valid_custom_url(u):
            return jsonify(error="custom URL must be a public http(s) address"), 400
        new["custom_url"] = u
    sources.configure(new)
    sources.reset_health()
    if sources.CFG["source"] != old["source"] or sources.CFG["custom_url"] != old["custom_url"]:
        t = sources.test(sources.CFG["source"])            # never switch to a source that cannot give candles
        if t["candles"] is None or any(e.startswith("candles") for e in t["errors"]):
            sources.configure(old)
            sources.reset_health()
            return jsonify(error="not switched - " + "; ".join(t["errors"] or ["no candles"])), 400
    save_json(SRC_FILE, dict(sources.CFG))
    if sources.CFG["source"] != old["source"] or sources.CFG["custom_url"] != old["custom_url"]:
        with LOCK:                                          # other candles: forget the old series, load the new source
            DATA.clear()
        UCACHE.clear()
        PAPER._mcache.clear()
        threading.Thread(target=warmup, daemon=True, name="warmup").start()
    return jsonify(source_public())


@app.post("/api/source/test")
def source_test():
    src = str((request.get_json(silent=True) or {}).get("source", ""))
    if src not in [s["id"] for s in sources.LIST]:
        return jsonify(error="unknown source"), 400
    return jsonify(clean(sources.test(src)))


@app.get("/api/config")
def config():
    return jsonify(symbols=SYMBOLS, risks={k: dict(v) for k, v in PROFILES.items()},
                   modes=[{"tf": k, "label": f"{k}>{span_short(k, m['hz'])}", "name": m["name"]} for k, m in MODES.items()],
                   consensus=list(CONSENSUS_TFS), n_candles=N_CANDLES, cost=core.COST,
                   candle_tfs=list(CANDLE_TIMEFRAMES))


@app.get("/api/candles")
def candles():
    sym, tf = request.args.get("sym", SYMBOLS[0]), request.args.get("tf", "1h")
    if sym not in SYMBOLS or tf not in MODES:
        return jsonify(error="bad sym/tf"), 400
    force = request.args.get("force") == "1"
    try:
        raw = None if force else dget((sym, tf))
        full = raw is not None
        if raw is None:
            if force or not has_cache(sym, tf):
                try:
                    raw, full = fetch_recent(sym, tf), False
                except Exception:
                    raw = None
            if raw is None or force:
                raw, full = ensure(sym, tf, force), True
        d = raw.copy()
        d["ema"] = d["close"].ewm(span=20, adjust=False).mean()
        n24 = 86400000 // TF_MS[tf]
        last = float(d["close"].iloc[-1])
        ch = (last / float(d["close"].iloc[-n24 - 1]) - 1) * 100 if len(d) > n24 + 1 else 0.0
        t = d.tail(N_CANDLES)
        return jsonify(clean({"sym": sym, "tf": tf, "last": last, "ch24": ch, "n": len(d), "full": full,
                              "c": t[["t", "open", "high", "low", "close", "ema"]].values.tolist()}))
    except Exception as e:
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


@app.post("/api/predict")
def predict():
    sym, tf, key = args(request.get_json(force=True))
    mode = MODES[tf]

    def fn():
        progress("loading candles of all coins")
        ensure_peers(tf)
        progress(f"updating {sym.split('/')[0]} to the latest candle")
        raw = update_data(sym, tf, ensure(sym, tf))
        dset((sym, tf), raw)
        progress("training the model and predicting (this is the slow part)")
        r = predict_now(raw, PROFILES[key], mode, sym, peers(tf), dict(FUND), cache=UCACHE, reuse=1)
        if "err" not in r:
            record(sym, tf, mode, key, r)
            LAST["p"] = (sym, mode, key, r)
        return {"sym": sym, "tf": tf, "risk": key, "mode": mode["name"], "r": r}
    return job(fn)


@app.post("/api/backtest")
def backtest():
    sym, tf, key = args(request.get_json(force=True))
    mode = MODES[tf]

    def fn():
        progress("loading candles of all coins")
        ensure_peers(tf)
        progress("backtesting (walk-forward training, can take a minute)")
        r = run_backtest(ensure(sym, tf), PROFILES[key], mode, sym, peers(tf), dict(FUND))
        if "err" in r:
            return {"r": r}
        w, c = grade(r)
        eq = np.asarray(r.get("eq", []), dtype=float)
        if len(eq) > 300:                                   # thin the curve for the phone
            eq = eq[np.linspace(0, len(eq) - 1, 300).astype(int)]
        r = {k: v for k, v in r.items() if k != "eq"}
        return {"sym": sym, "tf": tf, "risk": key, "mode": mode["name"], "grade": w, "color": c,
                "eq": eq, "r": r}
    return job(fn)


@app.post("/api/consensus")
def consensus():
    sym, _, key = args(request.get_json(force=True))

    def fn():
        out = []
        for i, tf in enumerate(CONSENSUS_TFS):
            progress(f"{tf}: loading candles ({i + 1}/{len(CONSENSUS_TFS)})")
            ensure_peers(tf)
            raw = update_data(sym, tf, ensure(sym, tf))
            dset((sym, tf), raw)
            progress(f"{tf}: training and predicting ({i + 1}/{len(CONSENSUS_TFS)})")
            r = predict_now(raw, PROFILES[key], MODES[tf], sym, peers(tf), dict(FUND), cache=UCACHE, reuse=1)
            if "err" in r:
                raise RuntimeError(f"{tf}: {r['err']}")
            out.append({"tf": tf, "mode": MODES[tf]["name"], "r": r})
        side, kind = consensus_verdict([o["r"]["side"] for o in out])
        return {"sym": sym, "risk": key, "side": side, "kind": kind, "items": out}
    return job(fn)


@app.get("/api/job/<jid>")
def job_state(jid):
    with JOBS_LOCK:
        j = JOBS.get(jid)
    return jsonify(j) if j else (jsonify(state="error", error="job expired"), 404)


def worker():
    """24/7 background loop: keep every coin's 1h data warm (the PAPER, Telegram, news and evaluation loops run in their own threads)."""
    time.sleep(20)                                          # the start-up warm-up goes first
    while True:
        try:
            with ThreadPoolExecutor(max_workers=len(SYMBOLS)) as ex:
                list(ex.map(lambda s: dget((s, "1h")) is not None and refresh(s, "1h"), SYMBOLS))
        except Exception:
            log.exception("worker error")
        time.sleep(30)


PAPER = PaperRunner(dget, dset, peers, FUND, lambda s, mode, key, r: record(s, mode["tf"], mode, key, r),
                    notify=lambda text: NOTE.send(text, ttl=OUTBOX_TTL),
                    user_busy=lambda: USER["n"] > 0, refresh=refresh)


@app.get("/api/paper")
def paper_state():
    return jsonify(clean(PAPER.snapshot()))


@app.get("/api/paper/live")
def paper_live():
    try:
        since = int(request.args.get("since", 0))
    except ValueError:
        since = 0
    return jsonify(clean(PAPER.live_feed(since)))


@app.get("/api/paper/export")
def paper_export():
    PAPER.paper.save()
    return Response(json.dumps(load_json(PaperAccount.FILE, {})), mimetype="application/json",
                    headers={"Content-Disposition": "attachment; filename=paper_state.json"})


@app.post("/api/paper/import")
def paper_import():
    st = request.get_json(force=True)
    if not isinstance(st, dict) or "wallet" not in st:
        return jsonify(error="not a paper_state.json backup"), 400
    save_json(PaperAccount.FILE, st)
    PAPER.paper = PaperAccount()
    PAPER.attach()
    return jsonify(ok=True)


@app.post("/api/paper/<name>")
def paper_act(name):
    try:
        msg = PAPER.act(name, request.get_json(silent=True) or {}, LAST.get("p"))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(clean(PAPER.snapshot()))


# ======================================================================
#  v2: CANDLES / HISTORY / SETTINGS / SENTIMENT tabs (ported from the Kivy app)
# ======================================================================
NOTE = Notifier()
HIST_LOCK, EVAL_LOCK, EVAL = threading.RLock(), threading.Lock(), {"busy": False}
BOT = load_json("bot_score.json", {"score": 0, "hits": 0, "misses": 0, "n": 0})
if not isinstance(BOT, dict):
    BOT = {"score": 0, "hits": 0, "misses": 0, "n": 0}
COL = {1: "green", -1: "red", 0: "muted"}


def apply_bot_score(e):
    """Score a newly judged entry once; update bot_score.json (same as the app)."""
    if e.get("scored"):
        return 0
    pts = score_entry(e)
    if pts == 0 and e.get("ret") is None:
        return 0
    e["scored"], e["pts"] = True, pts
    BOT["score"] = int(BOT.get("score", 0)) + pts
    BOT["n"] = int(BOT.get("n", 0)) + (1 if pts != 0 or e.get("side") else 0)
    if pts > 0:
        BOT["hits"] = int(BOT.get("hits", 0)) + 1
    elif pts < 0:
        BOT["misses"] = int(BOT.get("misses", 0)) + 1
    save_json("bot_score.json", BOT)
    return pts


def tg_auto(sym, tf, mode, key, r):
    """AUTO-SEND WHEN SIGNAL CHANGES (+ ONLY LONG/SHORT), like the app's on_prediction."""
    st = NOTE.st
    if not st.get("auto"):
        return
    changed = NOTE.last_sent.get((sym, tf)) != r["side"]
    if changed and (not st.get("only") or r["side"] != 0):
        NOTE.last_sent[(sym, tf)] = r["side"]
        NOTE.send(format_msg(sym, mode, key, r), ttl=msg_ttl(mode))


def hist_entry_text(e):
    """Full Telegram text for one history entry (same as the app's _format_history_entry)."""
    when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(e.get("t", 0) / 1000))
    reasons, side = e.get("reasons") or [], e.get("side", 0)
    if e.get("type") == "candle":
        word = {1: "BULLISH", -1: "BEARISH", 0: "NEUTRAL"}.get(side, "NEUTRAL")
        lines = ["🕯 Candle pattern forecast", f"Time: {when} UTC", f"Coin: {e.get('sym', '?')}  |  TF: {e.get('tf', '?')}",
                 f"Signal: {word}", f"Pattern: {e.get('pattern', 'n/a')} ({e.get('pattern_bias', 'neutral')})",
                 f"Strength: {float(e.get('strength') or abs(e.get('heuristic_score') or 0)):.0%}",
                 f"Price: {fmt_price(e.get('price', 0))}  →  sketch {fmt_price(e.get('target', e.get('price', 0)))}"]
        if reasons:
            lines.append("Why: " + "; ".join(str(x) for x in reasons[:3]))
    else:
        word = {1: "🟢 LONG", -1: "🔴 SHORT", 0: "⚪ NO TRADE"}.get(side, "⚪ NO TRADE")
        lines = ["📊 Pooya Crypto Lab prediction", f"Time: {when} UTC",
                 f"Coin: {e.get('sym', '?')}  |  horizon: {e.get('name', '?')}  |  risk: {e.get('risk_key', '?')}",
                 f"Signal: {word}", f"Price: {fmt_price(e.get('price', 0))}",
                 f"P(long) {(e.get('p_up') or 0) * 100:.1f}% (base {(e.get('base_u') or 0) * 100:.0f}%)",
                 f"P(short) {(e.get('p_dn') or 0) * 100:.1f}% (base {(e.get('base_d') or 0) * 100:.0f}%)",
                 f"Expected move: {e.get('er', 0):+.3f}% → ~{fmt_price(e.get('target') or e.get('price') or 0)}"]
        if side and e.get("sl") is not None and e.get("tp") is not None:
            lines.append(f"Stop {fmt_price(e['sl'])}  |  Target {fmt_price(e['tp'])}")
        if reasons:
            lines.append("Why: " + "; ".join(str(x) for x in reasons[:4]))
        if e.get("pool") or e.get("gbm"):
            lines.append(f"Model: {e.get('gbm', '?')}  |  pool {e.get('pool', 1)} coin(s)  |  funding {'on' if e.get('fund') else 'off'}")
    ret = e.get("ret")
    if ret is None:
        lines.append("Verdict: ⏳ PENDING — waiting for horizon to end")
    elif side:
        ok = side * ret > 0
        lines.append(f"Verdict: {'✅ RIGHT' if ok else '❌ WRONG'}  |  price moved {ret:+.3f}%")
        if e.get("win") is not None:
            lines.append(f"Trade (SL/TP rules): {'WIN' if e['win'] else 'LOSS'}")
        if e.get("pts") is not None:
            lines.append(f"Bot points: {e['pts']:+d}")
    else:
        lines.append(f"Verdict: no trade  |  price moved {ret:+.3f}%")
    lines.append("Not financial advice.")
    return "\n".join(lines)


def hist_card(e):
    """One HISTORY card as plain data for the page (same content as the app's _card)."""
    when = time.strftime("%m-%d %H:%M", time.gmtime(e.get("t", 0) / 1000))
    side, ret = e.get("side", 0), e.get("ret")
    why = "; ".join(str(x) for x in (e.get("reasons") or [])[:2])
    if ret is None:
        verdict, vcol = "⏳ PENDING — open for check after horizon", "amber"
    elif side:
        ok = side * ret > 0
        pts = e.get("pts")
        verdict = ("✅ RIGHT" if ok else "❌ WRONG") + f"  |  moved {ret:+.3f}%" + (f"  |  pts {pts:+d}" if pts is not None else "")
        vcol = "green" if ok else "red"
    else:
        verdict, vcol = f"· no trade  |  moved {ret:+.3f}%", "muted"
    if e.get("type") == "candle":
        word = {1: "BULLISH", -1: "BEARISH", 0: "NEUTRAL"}.get(side, "NEUTRAL")
        head = f"{when} UTC | {e.get('sym', '?')} | {e.get('tf', '?')} | CANDLE: {word}"
        lines = [f"Pattern: {e.get('pattern', 'n/a')} ({e.get('pattern_bias', 'neutral')})  "
                 f"str {float(e.get('strength') or abs(e.get('heuristic_score') or 0)):.0%}",
                 f"Price {fmt_price(e.get('price', 0))}  →  sketch {fmt_price(e.get('target', e.get('price', 0)))}"]
    else:
        word = {1: "LONG", -1: "SHORT", 0: "NO TRADE"}.get(side, "NO TRADE")
        head = f"{when} UTC | {e.get('sym', '?')} | next {e.get('name', '?')} | {word} | risk {e.get('risk_key', '?')}"
        lv = f"price {fmt_price(e.get('price', 0))}"
        if side and e.get("sl") is not None and e.get("tp") is not None:
            lv += f"  |  SL {fmt_price(e['sl'])}  TP {fmt_price(e['tp'])}"
        lines = [f"P↑ {(e.get('p_up') or 0) * 100:.0f}%  P↓ {(e.get('p_dn') or 0) * 100:.0f}%  exp {e.get('er', 0):+.3f}%  →  "
                 f"{fmt_price(e.get('target') or e.get('price') or 0)}", lv]
    if why:
        lines.append("Why: " + why)
    return {"head": head, "lines": lines, "verdict": verdict, "color": vcol if ret is not None else COL.get(side, "muted")}


def hist_summary():
    with HIST_LOCK:
        h = list(HIST)
    score = int(BOT.get("score", 0))
    done = [e for e in h if e.get("ret") is not None and e.get("side", 0) != 0]
    out = {"score": score, "hits": BOT.get("hits", 0), "misses": BOT.get("misses", 0), "label": bot_score_label(score),
           "saved": len(h), "cap": HISTORY_CAP, "pending": sum(1 for e in h if e.get("ret") is None),
           "evaluating": EVAL["busy"], "judged": None}
    if done:
        ok = sum(1 for e in done if e["side"] * e["ret"] > 0)
        lo, hi = wilson(ok, len(done))
        out["judged"] = {"ok": ok, "n": len(done), "pct": ok / len(done) * 100, "lo": lo * 100, "hi": hi * 100,
                         "avg": sum(e["side"] * e["ret"] for e in done) / len(done)}
    return out, h


def evaluate_history():
    """Judge every pending prediction whose horizon has ended (port of the app's _eval_thread)."""
    with EVAL_LOCK:
        if EVAL["busy"]:
            return []
        EVAL["busy"] = True
    newly = []
    try:
        with HIST_LOCK:
            groups = {(e.get("sym"), e.get("tf")) for e in HIST if e.get("ret") is None and e.get("sym") and e.get("tf")}
        for (s, tf) in groups:
            try:
                raw = dget((s, tf))
                if raw is None:
                    raw = fetch_data(s, tf, TF_DAYS[tf]) if tf in TF_DAYS else fetch_klines_custom(s, tf, 200)
                if tf in TF_MS and tf != "3M":
                    raw = update_data(s, tf, raw)
                dset((s, tf), raw)
            except Exception:
                continue
            with HIST_LOCK:
                for e in HIST:
                    if e.get("sym") != s or e.get("tf") != tf or e.get("ret") is not None:
                        continue
                    if e.get("type") == "candle":
                        hz, tfm = int(e.get("n_ahead") or e.get("hz") or 2), TF_MS.get(tf)
                        if not tfm:
                            continue
                        end_t = int(e["t"]) + (hz - 1) * tfm
                        if end_t + tfm > int(time.time() * 1000):
                            continue
                        row = raw[raw["t"] == end_t] if "t" in raw.columns else raw.iloc[0:0]
                        if row.empty:
                            later = raw[raw["t"] >= end_t]
                            if later.empty:
                                continue
                            row = later.iloc[:1]
                        e["ret"] = float(row["close"].iloc[0] / e["price"] - 1) * 100
                        newly.append(e)
                    else:
                        e["ret"] = judge_entry(raw, e)
                        if e["ret"] is not None:
                            e["win"] = judge_win(raw, e)
                            newly.append(e)
        with HIST_LOCK:
            for e in newly:
                apply_bot_score(e)
            save_json("history.json", HIST)
    finally:
        EVAL["busy"] = False
    if newly and NOTE.st.get("auto"):
        gained = sum(int(e.get("pts") or 0) for e in newly)
        sc = int(BOT.get("score", 0))
        lines = [f"✅ Evaluated {len(newly)}  |  bot {gained:+d} pts  |  score {sc:+d}", bot_score_label(sc)]
        for e in newly[-8:]:
            side = e.get("side", 0)
            mark = "✓" if side and e["side"] * e["ret"] > 0 else ("✗" if side else "·")
            lines.append(f"{mark} {e.get('sym', '?')} {({1: 'L', -1: 'S', 0: '—'}).get(side, '?')} "
                         f"{e.get('name', e.get('tf', '?'))} {e['ret']:+.2f}%  pts {int(e.get('pts') or 0):+d}")
        lines.append("Not financial advice.")
        NOTE.send("\n".join(lines), ttl=OUTBOX_TTL)
    return newly


@app.get("/api/history")
def history_get():
    summ, h = hist_summary()
    return jsonify(clean({"summary": summ, "cards": [hist_card(e) for e in reversed(h[-HISTORY_SHOWN:])]}))


@app.post("/api/history/evaluate")
def history_eval():
    def fn():
        newly = evaluate_history()
        return {"n": len(newly), "gained": sum(int(e.get("pts") or 0) for e in newly), "score": int(BOT.get("score", 0))}
    return job(fn)


@app.post("/api/history/clear")
def history_clear():
    with HIST_LOCK:
        HIST.clear()                       # bot score survives, like the app
        save_json("history.json", HIST)
    return jsonify(ok=True)


@app.post("/api/history/send")
def history_send():
    what = (request.get_json(silent=True) or {}).get("what", "last")
    if not NOTE.ready():
        return jsonify(error="Set bot token and chat ID in SETTINGS first"), 400
    with HIST_LOCK:
        h = list(HIST)
    if what == "last":
        if not h:
            return jsonify(error="History is empty: run PREDICT or candle analysis first"), 400
        NOTE.send(hist_entry_text(h[-1]), ttl=OUTBOX_TTL)
    else:
        summ, _ = hist_summary()
        done = [e for e in h if e.get("ret") is not None and e.get("side", 0) != 0]
        lines = ["📋 Bot scoreboard — Pooya Crypto Lab", f"Score: {summ['score']:+d}   hits {summ['hits']} / misses {summ['misses']}",
                 summ["label"], f"History: {len(h)}/{HISTORY_CAP}"]
        if done:
            j = summ["judged"]
            lines.append(f"Judged here: {j['ok']}/{j['n']} correct ({j['pct']:.0f}%, CI {j['lo']:.0f}-{j['hi']:.0f}%)")
            for e in done[-5:]:
                mark = "✓" if e["side"] * e["ret"] > 0 else "✗"
                lines.append(f"  {mark} {e.get('sym', '?')} {({1: 'L', -1: 'S'}).get(e['side'], '?')} "
                             f"{e.get('name', e.get('tf', '?'))} {e['ret']:+.2f}%")
        else:
            lines.append("No judged signals yet — press EVALUATE after horizons end.")
        lines.append("Not financial advice.")
        NOTE.send("\n".join(lines), ttl=OUTBOX_TTL)
    return jsonify(ok=True)


# ---------------------------- CANDLES tab ----------------------------
def closed_candles(sym, tf, min_n=120):
    """Prefer already-downloaded history in memory/cache so pattern analysis is instant and
    consistent with the rest of the bot. Only hit the network for a small recent window when
    nothing is cached yet (avoids the old behaviour of re-fetching 120 candles on every open/analyze)."""
    now_ms = int(time.time() * 1000)
    raw = dget((sym, tf))
    if raw is None or len(raw) < 4:
        # try disk cache / full download once, then fall back to a light recent fetch
        try:
            if has_cache(sym, tf):
                raw = ensure(sym, tf)
            else:
                raw = fetch_klines_custom(sym, tf, max(min_n, 120))
        except Exception:
            raw = fetch_klines_custom(sym, tf, max(min_n, 120))
        if raw is not None and len(raw) >= 4:
            try:
                dset((sym, tf), raw)
            except Exception:
                pass
    if raw is None or len(raw) == 0:
        return _frame([])
    # keep only closed candles (open time + duration <= now)
    mask = [candle_end_ms(int(t), tf) <= now_ms for t in raw["t"]]
    return raw.loc[mask].reset_index(drop=True)


def rows(df):
    return df[["t", "open", "high", "low", "close"]].values.tolist()


def pat_args(body):
    sym, tf = body.get("sym", SYMBOLS[0]), body.get("tf", "5m")
    if sym not in SYMBOLS or tf not in CANDLE_TIMEFRAMES:
        raise ValueError("bad sym/tf")
    return sym, tf


@app.get("/api/pattern")
def pattern_get():
    try:
        sym, tf = pat_args(request.args)
        df = closed_candles(sym, tf)
        res = detect_candle_pattern(df)
        # only send the recent window to the browser (full series can be thousands of bars)
        view = df.tail(80) if len(df) > 80 else df
        return jsonify(clean({"sym": sym, "tf": tf, "n": len(df), "c": rows(view),
                              "latest": {k: res[k] for k in ("pattern", "bias", "detail", "strength")}}))
    except Exception as e:
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


@app.post("/api/pattern/analyze")
def pattern_analyze():
    try:
        sym, tf = pat_args(request.get_json(force=True))
        df = closed_candles(sym, tf)
        if len(df) < 4:
            return jsonify(error="Load at least four closed candles first"), 400
        r = analyze_candle_heuristic(df, timeframe=tf)
    except Exception as e:
        return jsonify(error=f"{type(e).__name__}: {e}"), 500
    side, strength, n_ahead = r["side"], r.get("strength", abs(r.get("score", 0))), r.get("n_ahead", CANDLE_FORECAST_N)
    pct = (r["projected"] / r["price"] - 1) * 100 if r["price"] else 0.0
    others = r.get("all_patterns") or []
    last_t = int(df.iloc[-1]["t"])
    tfm = candle_end_ms(last_t, tf) - last_t
    why = [f"pattern {r['pattern']['pattern']} ({r['pattern']['bias']})", f"strength {strength:.0%}",
           f"sketching next {n_ahead} bars from classical shapes"]
    if others:
        why.append("also: " + ", ".join(p["pattern"] for p in others[1:3]))
    word = "BULLISH" if side == 1 else "BEARISH" if side == -1 else "NEUTRAL"
    # Only save meaningful patterns to HISTORY (plain "Bullish/Bearish candle" with low strength is ~coin-flip noise)
    weak_names = {"Bullish candle", "Bearish candle", "Spinning top", "Doji", "No clear pattern", "Insufficient data"}
    is_weak = (r["pattern"]["pattern"] in weak_names and strength < 0.55) or strength < 0.40 or side == 0
    if not is_weak:
        entry = {"type": "candle", "sym": sym, "mode": "CANDLE", "name": f"Candle pattern ({tf})", "tf": tf, "hz": int(n_ahead),
                 "risk_key": "pattern", "t": last_t + tfm, "side": side, "p_up": None, "p_dn": None, "er": pct,
                 "price": r["price"], "target": r["projected"], "sl": None, "tp": None, "ret": None, "win": None,
                 "scored": False, "pattern": r["pattern"]["pattern"], "pattern_bias": r["pattern"]["bias"],
                 "trend_return": 0.0, "momentum_return": 0.0, "heuristic_score": r.get("score", 0.0), "strength": strength,
                 "detail": r["pattern"].get("detail", ""), "n_ahead": n_ahead, "reasons": why, "created": time.time()}
        with HIST_LOCK:
            if not any(e.get("type") == "candle" and e.get("sym") == sym and e.get("tf") == tf and e.get("t") == entry["t"] for e in HIST):
                HIST.append(entry)
                del HIST[:-HISTORY_CAP]
                save_json("history.json", HIST)
        if NOTE.ready():
            NOTE.send(f"🕯 Candle pattern forecast\n{sym} | {tf} | closed candles\n"
                      f"Pattern: {entry['pattern']} ({entry['pattern_bias']}) strength {strength:.0%}\n"
                      f"Bias: {word} | sketching next {n_ahead} candles from classical shapes\n"
                      f"Close: {fmt_price(r['price'])} | sketch end ~ {fmt_price(r['projected'])} ({pct:+.3f}%)\n"
                      "Pattern-only sketch; not a calibrated probability, guarantee, or financial advice.", ttl=OUTBOX_TTL)
    view = df.tail(80) if len(df) > 80 else df
    return jsonify(clean({"sym": sym, "tf": tf, "c": rows(view), "forecast": rows(r["forecast"]), "side": side, "word": word,
                          "pattern": r["pattern"]["pattern"], "bias": r["pattern"]["bias"], "strength": strength,
                          "n_ahead": n_ahead, "price": r["price"], "projected": r["projected"], "pct": pct,
                          "also": [f"{p['pattern']} ({p['bias'][:4]})" for p in others[1:4]],
                          "saved": not is_weak}))


# ---------------------------- SETTINGS tab (Telegram) ----------------------------
@app.get("/api/settings")
def settings_get():
    return jsonify(dict(NOTE.public(), storage=core.remote_status()))


@app.post("/api/settings")
def settings_save():
    NOTE.save(request.get_json(force=True))
    return jsonify(dict(NOTE.public(), storage=core.remote_status()))


@app.post("/api/tg/find")
def tg_find():
    try:
        cid = NOTE.find_chat_id((request.get_json(silent=True) or {}).get("token", ""))
        return jsonify(chat_id=cid)
    except Exception as e:
        return jsonify(error=safe_err(e, NOTE.creds()[0])), 400


@app.post("/api/tg/test")
def tg_test():
    tok, chat = NOTE.creds()
    try:
        tg_send(tok, chat, "✅ Pooya Crypto Lab: Telegram connection works.")
        return jsonify(ok=True)
    except Exception as e:
        return jsonify(error=safe_err(e, tok)), 400


# ---------------------------- SENTIMENT tab ----------------------------
NLOCK = threading.RLock()
NEWS = {"items": [], "fng": "", "info": "", "busy": False, "an": {}}
_cfg = load_json("news_sources.json", {})
NEWS["cfg"] = N.news_defaults()
if isinstance(_cfg, dict):
    NEWS["cfg"].update({k: v for k, v in _cfg.items() if k in NEWS["cfg"]})
_items = load_json("news_cache.json", [])
NEWS["items"] = _items if isinstance(_items, list) else []
_al = load_json("news_alerted.json", [])
NEWS["alerted"] = set(_al) if isinstance(_al, list) else set()
XCFG = load_json("x_sentiment.json", {})
XCFG = XCFG if isinstance(XCFG, dict) else {}


def x_creds():
    tok = os.environ.get("X_BEARER_TOKEN", "").strip() or str(XCFG.get("bearer_token", "")).strip()
    users = [u.strip().lstrip("@") for u in str(XCFG.get("usernames", N.DEFAULT_X_USERS)).splitlines() if u.strip()][:20]
    return tok, users


def analysis(it):
    a = NEWS["an"].get(it["id"])
    if a is None:
        a = N.analyze_item(it)
        NEWS["an"][it["id"]] = a
        if len(NEWS["an"]) > 1500:
            NEWS["an"] = {}
    return a


def news_alerts(fresh):
    """Telegram alert for strong, fresh, price-relevant signals on the main coins (max 3 per refresh)."""
    sent, now = 0, time.time()
    for it in fresh:
        if sent >= 3 or it["id"] in NEWS["alerted"] or now - it["ts"] > 7200:
            continue
        an = analysis(it)
        if not an["relevant"]:
            continue
        best = max(((c, d) for c, d in an["coins"].items() if c in N.MAIN_COINS), key=lambda x: abs(x[1]["s"]), default=None)
        if best is None or abs(best[1]["s"]) < 0.7:
            continue
        c, d = best
        NEWS["alerted"].add(it["id"])
        sent += 1
        NOTE.send(f"NEWS SIGNAL  {c}  {N.sig_label(d['s'])} {int(abs(d['s']) * 100)}%\n{it['title']}\n"
                  f"{it['src']}  {it['url']}\nWord-list heuristic, not financial advice.", ttl=3600)
    if sent:
        save_json("news_alerted.json", list(NEWS["alerted"])[-500:])


def news_refresh():
    with NLOCK:
        if NEWS["busy"]:
            return False
        NEWS["busy"] = True
        cfg = dict(NEWS["cfg"])
    try:
        tok, users = x_creds()
        try:
            items, ok, total, errs = N.fetch_news_all(cfg, tok, users)
            fng = N.fetch_fng()
        except Exception as e:
            items, ok, total, errs, fng = [], 0, 0, [f"fatal: {type(e).__name__}"], ""
        with NLOCK:
            old_ids = {i["id"] for i in NEWS["items"]}
            NEWS["items"] = N.merge_news(NEWS["items"], items)
            save_json("news_cache.json", NEWS["items"])
            if fng:
                NEWS["fng"] = fng
            info = f"{ok}/{total} sources OK"
            if errs:
                info += "  (failed: " + ", ".join(errs[:2]) + (" ..." if len(errs) > 2 else "") + ")"
            NEWS["info"] = info + "  |  updated " + time.strftime("%H:%M") + " UTC"
            fresh = [i for i in NEWS["items"] if i["id"] not in old_ids]
        if NOTE.st.get("news_alerts"):
            news_alerts(fresh)
    finally:
        NEWS["busy"] = False
    return True


def tone(s):
    return "green" if s >= N.SIG_TH else "red" if s <= -N.SIG_TH else "muted"


@app.get("/api/news")
def news_get():
    flt, price_only = request.args.get("filter", "ALL"), request.args.get("price_only", "1") == "1"
    now = time.time()
    with NLOCK:
        items = list(NEWS["items"])
    pairs = [(it, analysis(it)) for it in items if now - it["ts"] <= N.NEWS_MAX_AGE]
    base = [(it, an) for it, an in pairs if an["coins"] and (an["relevant"] or not price_only)]
    agg = N.aggregate_signals(base, now)
    badges = []
    for key in ["ALL"] + N.MAIN_COINS + ["MKT", "OTHER"]:
        codes = (list(agg) if key == "ALL" else ["MARKET"] if key == "MKT" else
                 [c for c in agg if c not in N.MAIN_COINS and c != "MARKET"] if key == "OTHER" else [key])
        sel = [agg[c] for c in codes if c in agg]
        n = sum(a["n"] for a in sel)
        if not n:
            badges.append({"k": key, "val": "—", "label": "", "c": "muted", "n": 0})
            continue
        s = sum(a["score"] * a["n"] for a in sel) / max(1, n)
        c = tone(s)
        badges.append({"k": key, "val": f"{s:+.2f}", "label": {"green": "BULL", "red": "BEAR"}.get(c, "FLAT"), "c": c, "n": n})

    def passes(an):
        if flt == "ALL":
            return True
        if flt == "OTHER":
            return any(c not in N.MAIN_COINS and c != "MARKET" for c in an["coins"])
        if flt == "MKT":
            return "MARKET" in an["coins"]
        return flt in an["coins"]
    shown = [(it, an) for it, an in base if passes(an)][:N.NEWS_SHOWN]
    cards = []
    for it, an in shown:
        coins = sorted(an["coins"].items(), key=lambda x: (x[0] != flt, -abs(x[1]["s"])))[:4]
        cards.append({"src": it["src"], "ago": N.ago(it["ts"]), "title": it["title"], "url": it.get("url", ""),
                      "c": tone(coins[0][1]["s"]) if coins else "muted",
                      "coins": [{"coin": c, "label": N.sig_label(d["s"]), "pct": int(abs(d["s"]) * 100),
                                 "why": ", ".join(d["why"]), "c": tone(d["s"])} for c, d in coins]})
    return jsonify(clean({"badges": badges, "items": cards, "fng": NEWS["fng"], "info": NEWS["info"],
                          "busy": NEWS["busy"], "total": len(items)}))


@app.post("/api/news/refresh")
def news_refresh_api():
    if NEWS["busy"]:
        return jsonify(ok=True, busy=True)
    threading.Thread(target=news_refresh, daemon=True).start()
    return jsonify(ok=True)


@app.get("/api/news/sources")
def news_sources_get():
    tok, _ = x_creds()
    return jsonify(dict(NEWS["cfg"], x_users=XCFG.get("usernames", N.DEFAULT_X_USERS), has_x_token=bool(tok)))


@app.post("/api/news/sources")
def news_sources_save():
    global XCFG
    b = request.get_json(force=True)
    with NLOCK:
        NEWS["cfg"] = {"rss": str(b.get("rss", "")).strip(), "tg": str(b.get("tg", "")).strip(),
                       "cc": bool(b.get("cc")), "reddit": bool(b.get("reddit"))}
        save_json("news_sources.json", NEWS["cfg"])
    users = [u.strip().lstrip("@") for u in str(b.get("x_users", "")).splitlines() if u.strip()][:20]
    XCFG = {"bearer_token": str(b.get("x_token") or "").strip() or XCFG.get("bearer_token", ""), "usernames": "\n".join(users)}
    save_json("x_sentiment.json", XCFG)
    threading.Thread(target=news_refresh, daemon=True).start()
    return jsonify(ok=True)


def news_loop():
    time.sleep(3)
    while True:
        try:
            news_refresh()
        except Exception:
            log.exception("news loop")
        time.sleep(300)


def eval_loop():
    time.sleep(60)
    while True:
        try:
            evaluate_history()
        except Exception:
            log.exception("eval loop")
        time.sleep(300)


def keep_alive():
    """Render's free plan sleeps after ~15 min without web traffic (which also stops the paper bot).
    On Render, RENDER_EXTERNAL_URL is set automatically; pinging our own public /health every 10 min keeps it awake.
    Disable with KEEP_ALIVE=0. (An external pinger such as UptimeRobot on /health does the same job.)"""
    import requests
    url = os.environ.get("RENDER_EXTERNAL_URL", "").rstrip("/")
    if not url or os.environ.get("KEEP_ALIVE", "1") == "0":
        return
    time.sleep(60)
    while True:
        try:
            requests.get(url + "/health", timeout=20)
        except Exception:
            pass
        time.sleep(600)


_started = False


def start_worker():
    global _started
    if not _started:
        _started = True
        threading.Thread(target=warmup, daemon=True, name="warmup").start()
        threading.Thread(target=worker, daemon=True, name="worker").start()
        threading.Thread(target=PAPER.loop, daemon=True, name="paper").start()
        threading.Thread(target=NOTE.loop, daemon=True, name="telegram").start()
        threading.Thread(target=news_loop, daemon=True, name="news").start()
        threading.Thread(target=eval_loop, daemon=True, name="eval").start()
        threading.Thread(target=keep_alive, daemon=True, name="keepalive").start()


start_worker()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), threaded=True)
