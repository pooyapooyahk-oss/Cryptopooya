"""Pooya Crypto Lab - web server (page 1: PREDICT).
All maths lives in core.py (the original app's logic, unchanged). This file only exposes it over HTTP
and keeps a background worker alive 24/7."""
import os, math, time, uuid, json, threading, logging
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, Response
import core
from paper_web import PaperRunner
from paper_engine import PaperAccount
from core import (SYMBOLS, MODES, PROFILES, TF_DAYS, TF_MS, N_CANDLES, CONSENSUS_TFS, MIN_TRADES, HISTORY_CAP,
                  fetch_data, fetch_recent, update_data, fetch_funding, has_cache, predict_now, run_backtest,
                  consensus_verdict, make_entry, load_json, save_json, span_short)

app = Flask(__name__, static_folder="static")
log = logging.getLogger("lab")
PASSWORD = os.environ.get("APP_PASSWORD", "")          # set it! empty = open to everybody

DATA, FUND, LOCK = {}, {}, threading.RLock()
JOBS, JOBS_LOCK = {}, threading.Lock()
HIST = load_json("history.json", [])
HIST = HIST if isinstance(HIST, list) else []
LAST = {}                                                  # last PREDICT result (for TRADE LAST)


def record(sym, tf, mode, key, r):
    """Same history entry the app writes after a prediction."""
    dup = any(e.get("sym") == sym and e.get("mode") == tf and e.get("risk_key") == key and e.get("t") == r["t"] for e in HIST)
    if not dup:
        HIST.append(make_entry(sym, tf, mode, key, r))
        del HIST[:-HISTORY_CAP]
        save_json("history.json", HIST)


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


def ensure(sym, tf, force=False):
    """Full history for (sym, tf); downloads once, then served from memory."""
    raw = dget((sym, tf))
    if raw is None or force:
        raw = fetch_data(sym, tf, TF_DAYS[tf], force)
        dset((sym, tf), raw)
    return raw


def ensure_peers(tf):
    for t in SYMBOLS:
        if dget((t, tf)) is None:
            try:
                dset((t, tf), fetch_data(t, tf, TF_DAYS[tf]))
            except Exception as e:
                log.warning("peer %s %s: %s", t, tf, e)
    for t in SYMBOLS:
        if t not in FUND:
            try:
                fd = fetch_funding(t)
                if fd is not None:
                    FUND[t] = fd
            except Exception:
                pass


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
        JOBS[jid] = {"state": "running", "t": time.time()}
        for k in [k for k, v in JOBS.items() if time.time() - v["t"] > 3600]:
            JOBS.pop(k, None)

    def run():
        try:
            out = {"state": "done", "result": clean(fn())}
        except Exception as e:
            log.exception("job failed")
            out = {"state": "error", "error": f"{type(e).__name__}: {e}"}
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


@app.get("/api/config")
def config():
    return jsonify(symbols=SYMBOLS, risks={k: dict(v) for k, v in PROFILES.items()},
                   modes=[{"tf": k, "label": f"{k}>{span_short(k, m['hz'])}", "name": m["name"]} for k, m in MODES.items()],
                   consensus=list(CONSENSUS_TFS), n_candles=N_CANDLES, cost=core.COST)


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
        ensure_peers(tf)
        raw = update_data(sym, tf, ensure(sym, tf))
        dset((sym, tf), raw)
        r = predict_now(raw, PROFILES[key], mode, sym, peers(tf), dict(FUND))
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
        ensure_peers(tf)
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
        for tf in CONSENSUS_TFS:
            ensure_peers(tf)
            raw = update_data(sym, tf, ensure(sym, tf))
            dset((sym, tf), raw)
            r = predict_now(raw, PROFILES[key], MODES[tf], sym, peers(tf), dict(FUND))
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
    """24/7 background loop. Page 1: keep every coin's 1h data warm.
    The PAPER account loop (every 30 s in the app) will be added here in the next step."""
    while True:
        try:
            ensure_peers("1h")
            for s in SYMBOLS:
                raw = dget((s, "1h"))
                if raw is not None:
                    dset((s, "1h"), update_data(s, "1h", raw))
        except Exception:
            log.exception("worker error")
        time.sleep(30)


PAPER = PaperRunner(dget, dset, peers, FUND, lambda s, mode, key, r: record(s, mode["tf"], mode, key, r))


@app.get("/api/paper")
def paper_state():
    return jsonify(clean(PAPER.snapshot()))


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
    return jsonify(ok=True)


@app.post("/api/paper/<name>")
def paper_act(name):
    try:
        msg = PAPER.act(name, request.get_json(silent=True) or {}, LAST.get("p"))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(clean(PAPER.snapshot()))


_started = False


def start_worker():
    global _started
    if not _started:
        _started = True
        threading.Thread(target=worker, daemon=True, name="worker").start()
        threading.Thread(target=PAPER.loop, daemon=True, name="paper").start()


start_worker()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), threaded=True)
