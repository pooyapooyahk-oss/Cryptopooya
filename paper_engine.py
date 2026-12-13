"""PAPER futures engine - copied unchanged from the app (no Kivy)."""
import time, threading, math
import numpy as np, pandas as pd, requests
import sources
from core import *
from core import _klines, _to_rows, _frame
# ======================================================================
#  PAPER FUTURES TRADING ENGINE (v21)
#  Simulated USDT-M perpetual futures account, isolated margin.
#  Positions are managed with real 1-minute candles (stop checked before target,
#  gap fills, stop slippage, taker/maker fees, 8-hour funding, liquidation).
#  No real orders are ever sent.
# ======================================================================
FUND_MS = 8 * 3600 * 1000
PAPER_CAP_CLOSED = 400
PAPER_CAP_THOUGHTS = 200
SENS_ORDER = ["very_strict", "strict", "normal", "relaxed", "loose", "turbo"]
SENS_LEVELS = {            # top_x multiplies the "top X% most confident bars" share; the rest loosen/tighten the other filters
    "very_strict": dict(label="VERY STRICT", top_x=0.5, ev_margin=0.04, tp_cost_x=2.0, reg_lo=0.15, reg_hi=0.93),
    "strict":      dict(label="STRICT",      top_x=0.75, ev_margin=0.03, tp_cost_x=1.75, reg_lo=0.10, reg_hi=0.95),
    "normal":      dict(label="NORMAL",      top_x=1.0, ev_margin=0.02, tp_cost_x=1.5, reg_lo=0.08, reg_hi=0.97),
    "relaxed":     dict(label="RELAXED",     top_x=2.0, ev_margin=0.0, tp_cost_x=1.1, reg_lo=0.02, reg_hi=0.99),
    "loose":       dict(label="LOOSE",       top_x=3.0, ev_margin=-0.02, tp_cost_x=0.9, reg_lo=0.0, reg_hi=1.0),
    "turbo":       dict(label="TURBO",       top_x=5.0, ev_margin=-0.05, tp_cost_x=0.7, reg_lo=0.0, reg_hi=1.0)}


# Entry filters the user can turn on/off in SETTINGS (True = filter active = harder to enter)
FILTER_KEYS = ("f_top", "f_er", "f_regime", "f_cost", "f_ev", "f_soft", "f_stale", "f_liq")
FILTER_DEFS = [
    ("f_top", "Top-confidence rank", "Only the strongest model scores may enter"),
    ("f_er", "Expected-move agrees", "Direction must match the model's expected price move"),
    ("f_regime", "Volatility regime", "Skip when market is too quiet or too wild"),
    ("f_cost", "Target vs costs", "Take-profit must be large enough vs fees"),
    ("f_ev", "Win-chance / EV", "Calibrated P(win) must beat break-even + margin"),
    ("f_soft", "Soft entry (paper)", "If hard filters fail, still allow a mild calibrated side"),
    ("f_stale", "Stale-signal check", "Reject if the signal candle is too old at open time"),
    ("f_liq", "Liquidation distance", "Reject if liq is too close to the stop"),
]


def paper_profile(key, sens, filters=None):
    """Risk profile with the chosen filter sensitivity applied (NORMAL = the original v21 behaviour)."""
    lv = SENS_LEVELS.get(sens) or SENS_LEVELS["normal"]
    p = dict(PROFILES[key])
    # cap raised to 0.60 so high+turbo can actually fire more often (was 0.50)
    p["top"] = min(0.60, p["top"] * lv["top_x"])
    for k in ("ev_margin", "tp_cost_x", "reg_lo", "reg_hi"):
        p[k] = lv[k]
    # per-filter on/off from SETTINGS (missing = on)
    for k in FILTER_KEYS:
        p[k] = True if filters is None else bool((filters or {}).get(k, True))
    return p


def sens_text(sens):
    lv = SENS_LEVELS.get(sens) or SENS_LEVELS["normal"]
    return (f"top-confidence share x{lv['top_x']:g} | win-chance margin {lv['ev_margin'] * 100:+.0f}pt | "
            f"target >= {lv['tp_cost_x']:g}x costs | volatility {lv['reg_lo'] * 100:.0f}-{lv['reg_hi'] * 100:.1f}%")
TF_MIN_TRADES = 20         # AUTO pauses a TF only after more evidence it is clearly losing (was 12)
TP_BUF = 0.0002            # a take-profit limit order only fills when price trades 0.02% THROUGH it

PAPER_DEFAULTS = dict(
    leverage=5.0, start_balance=1000.0,
    taker_fee=0.05, maker_fee=0.02,           # percent (Binance USDT-M regular tier)
    slip_bps=3.0, stop_slip_mult=2.0,         # market-order slippage in bps; stops slip this many times more
    mmr=0.5,                                  # maintenance margin, percent of notional
    funding_default=0.01,                     # percent per 8h, used only when real funding data is missing
    max_open=6, max_trades_day=120, daily_loss=8.0, max_dd=25.0,
    size_mode="risk", margin_pct=10.0, min_notional=5.0,
    tf="auto", risk="high", notify=False, sens="turbo", min_ev=-0.20,
    auto_tfs=["5m", "15m", "30m", "1h"],      # timeframes the AUTO mode may choose from
    be_at=1.0, trail_r=1.0, max_hold_x=3.0,   # breakeven trigger (R), trailing distance (R), max hold x horizon
    # entry filters (True = ON = stricter). Toggle in SETTINGS.
    f_top=False, f_er=True, f_regime=False, f_cost=False, f_ev=False,
    f_soft=True, f_stale=False, f_liq=True)

PAPER_LIMITS = {
    "leverage": (1, 125), "start_balance": (10, 1e7), "taker_fee": (0, 0.5), "maker_fee": (-0.05, 0.5),
    "slip_bps": (0, 100), "stop_slip_mult": (1, 10), "mmr": (0.1, 5), "funding_default": (-0.3, 0.3),
    "max_open": (1, 20), "max_trades_day": (1, 500), "min_ev": (-0.3, 0.3), "daily_loss": (0.5, 100), "max_dd": (1, 100),
    "margin_pct": (1, 100), "be_at": (0, 5), "trail_r": (0, 5), "max_hold_x": (1, 10)}

PAPER_FIELDS = [
    ("leverage", "Leverage (x, isolated margin)"),
    ("start_balance", "Start balance USDT (applies on RESET)"),
    ("taker_fee", "Taker fee % (market entry, stop, time exit)"),
    ("maker_fee", "Maker fee % (take-profit limit)"),
    ("slip_bps", "Slippage bps per market fill"),
    ("stop_slip_mult", "Stop slippage multiplier"),
    ("mmr", "Maintenance margin % (liquidation)"),
    ("funding_default", "Default funding % per 8h (no data)"),
    ("min_ev", "Min expected value % (0 = only positive; negative = also take slightly negative)"),
    ("max_open", "Max open positions"),
    ("max_trades_day", "Max new trades per UTC day"),
    ("daily_loss", "Daily loss limit % (pauses entries)"),
    ("max_dd", "Max drawdown % (pauses until RESUME)"),
    ("margin_pct", "Margin % of equity (margin sizing only)"),
    ("be_at", "Move stop to breakeven after +R (0 = off)"),
    ("trail_r", "Trailing stop distance in R (0 = breakeven only)"),
    ("max_hold_x", "Max hold x horizon while in profit (1 = no extension)"),
]


PAPER_PRESETS = {          # one tap = how often the bot is allowed to trade (position size/risk is NOT changed)
    "careful":  dict(sens="strict", auto_tfs=["15m", "30m", "1h", "4h"], max_open=3, max_trades_day=20, min_ev=0.0),
    "balanced": dict(sens="normal", auto_tfs=["15m", "30m", "1h", "4h"], max_open=4, max_trades_day=40, min_ev=-0.02),
    "active":   dict(sens="relaxed", auto_tfs=["5m", "15m", "30m", "1h"], max_open=6, max_trades_day=100, min_ev=-0.05),
    "turbo":    dict(sens="turbo", auto_tfs=["5m", "15m", "30m", "1h"], max_open=10, max_trades_day=300, min_ev=-0.25)}


def paper_clean_cfg(cfg):
    """Repair invalid text settings (e.g. a browser auto-translated 'high' into another language)."""
    if cfg.get("risk") not in PROFILES:
        cfg["risk"] = PAPER_DEFAULTS["risk"]
    if cfg.get("sens") not in SENS_LEVELS:
        cfg["sens"] = PAPER_DEFAULTS["sens"]
    if cfg.get("tf") != "auto" and cfg.get("tf") not in MODES:
        cfg["tf"] = "auto"
    if cfg.get("size_mode") not in ("risk", "margin"):
        cfg["size_mode"] = "risk"
    cfg["auto_tfs"] = [t for t in (cfg.get("auto_tfs") or []) if t in MODES] or list(PAPER_DEFAULTS["auto_tfs"])
    return cfg


def utc_hm(ms):
    return time.strftime("%m-%d %H:%M", time.gmtime(float(ms) / 1000))


def paper_liq_price(entry, side, lev, mmr):
    """Isolated-margin liquidation price (fees ignored)."""
    return entry * (1 - side * (1.0 / lev - mmr))


def _funding_at(df, ft, cfg):
    """Funding rate that applies at funding timestamp ft (ms): real data when available, else the default."""
    try:
        if df is not None and len(df):
            ts = df["t"].values.astype("int64")
            i = int(np.searchsorted(ts, ft + 60000, side="right")) - 1
            if i >= 0 and abs(int(ts[i]) - ft) < 300000:
                return float(df["rate"].values[i])
    except Exception:
        pass
    return cfg["funding_default"] / 100.0


def paper_close_calc(pos, px, reason, fee_rate, t_close):
    d, q = pos["side"], pos["qty"]
    gross = d * q * (px - pos["entry"])
    if reason == "LIQUIDATION":
        exit_fee = 0.0
        realized = -pos["margin"]                 # isolated margin: the whole margin is lost, nothing more
    else:
        exit_fee = q * px * fee_rate
        realized = max(-pos["margin"], gross - exit_fee - pos["funding"])
    return {"reason": reason, "px": px, "gross": gross, "exit_fee": exit_fee, "realized": realized,
            "t_close": int(t_close)}


def paper_step(pos, bars, cfg, fund_df=None):
    """Advance one position through CLOSED 1-minute bars [t, o, h, l, c, ...]. Returns a close result or None.
    Order inside a bar: funding -> liquidation / stop (worst case first) -> take-profit -> time exit."""
    d = pos["side"]
    slip = cfg["slip_bps"] / 1e4
    sslip = slip * cfg["stop_slip_mult"]
    taker, maker = cfg["taker_fee"] / 100.0, cfg["maker_fee"] / 100.0
    liq, sl, tp = pos["liq"], pos["sl"], pos["tp"]
    for b in bars:
        t, o, h, l, c = int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])
        if t < pos["next_t"]:
            continue
        sl = pos["sl"]                      # the stop can move (breakeven / trailing)
        tc = t + 60000
        for k in range(int(pos["fund_t"]) // FUND_MS + 1, tc // FUND_MS + 1):
            pos["funding"] += d * pos["qty"] * c * _funding_at(fund_df, k * FUND_MS, cfg)
        pos["fund_t"], pos["next_t"], pos["mark"] = tc, tc, c
        if d == 1:
            hit_liq, hit_sl, hit_tp = l <= liq, l <= sl, h >= tp * (1 + TP_BUF)
        else:
            hit_liq, hit_sl, hit_tp = h >= liq, h >= sl, l <= tp * (1 - TP_BUF)
        reason = px = None
        fee_rate = taker
        if hit_liq or hit_sl:
            liq_first = hit_liq and (not hit_sl or (liq >= sl if d == 1 else liq <= sl))
            if liq_first:
                reason, px = "LIQUIDATION", liq
            else:
                base = min(sl, o) if d == 1 else max(sl, o)          # gap through the stop fills at the open
                px = base * (1 - d * sslip)
                reason = "STOP"
                if (d == 1 and px <= liq) or (d == -1 and px >= liq):
                    reason, px = "LIQUIDATION", liq
        elif hit_tp:
            reason, px, fee_rate = "TARGET", tp, maker
        elif tc >= pos["exit_ms"]:
            exit0 = pos.get("exit0", pos["exit_ms"])
            hard = pos["t_open"] + max(1.0, float(cfg.get("max_hold_x", 1) or 1)) * (exit0 - pos["t_open"])
            if pos.get("trail_on") and d * (c - pos["entry"]) > 0 and tc < hard:
                if not pos.get("ext_noted"):
                    pos["ext_noted"] = True
                    pos.setdefault("ev", []).append(
                        "time exit postponed: trade is in profit and the trailing stop protects it")
            else:
                reason, px = "TIME", c * (1 - d * slip)
        if reason:
            return paper_close_calc(pos, px, reason, fee_rate, tc)
        _manage_profit(pos, h, l, cfg)
    return None


def _manage_profit(pos, h, l, cfg):
    """After a bar: once the trade has run be_at x R in our favour, lock breakeven (+costs) and trail behind the best price."""
    be_at = float(cfg.get("be_at", 0) or 0)
    trail_r = float(cfg.get("trail_r", 0) or 0)
    if be_at <= 0:
        return
    d = pos["side"]
    rd = pos.get("r_dist") or abs(pos["entry"] - pos["sl"])
    pos["r_dist"] = rd
    if rd <= 0:
        return
    best = pos.get("best", pos["entry"])
    best = max(best, h) if d == 1 else min(best, l)
    pos["best"] = best
    gain_r = d * (best - pos["entry"]) / rd
    if gain_r < be_at:
        return
    off = 2 * cfg["taker_fee"] / 100.0 + 2 * cfg["slip_bps"] / 1e4
    new_sl = pos["entry"] * (1 + d * off)
    if trail_r > 0:
        tr = best - d * trail_r * rd
        new_sl = max(new_sl, tr) if d == 1 else min(new_sl, tr)
    if (d == 1 and new_sl >= pos["tp"]) or (d == -1 and new_sl <= pos["tp"]):
        return
    if (new_sl > pos["sl"]) if d == 1 else (new_sl < pos["sl"]):
        first = not pos.get("trail_on")
        moved = abs(new_sl - pos.get("sl_noted", pos["sl"])) / rd
        pos["sl"], pos["trail_on"] = new_sl, True
        if first or moved >= 0.5:
            pos["sl_noted"] = new_sl
            pos.setdefault("ev", []).append(
                f"best move so far +{gain_r:.2f}R: stop moved to {fmt_price(new_sl)} (profit is protected)")


def paper_edge(r, p, mode, cfg):
    """Expected value of a signal in percent of price, using the calibrated win chance.
    EV = P*TP - (1-P)*SL - cost.  score = EV / sqrt(hold hours): profit per trade, mildly favouring faster trades."""
    try:
        d = int(r.get("side") or 0) or (1 if float(r["p_up"]) >= float(r["p_dn"]) else -1)
        pw = float(r["p_up"] if d == 1 else r["p_dn"])
        tp_pct = float(r["move"])
        sl_pct = tp_pct * p["sl"] / p["tp"]
        cost = 2 * cfg["taker_fee"] + 2 * cfg["slip_bps"] / 100.0
        ev = pw * tp_pct - (1 - pw) * sl_pct - cost
        hold_h = TF_MIN[mode["tf"]] * mode["hz"] / 60.0
        return {"side": d, "pw": pw, "tp": tp_pct, "sl": sl_pct, "cost": cost, "ev": ev,
                "ev_r": ev / sl_pct if sl_pct > 0 else 0.0, "hold_h": hold_h,
                "be_p": (sl_pct + cost) / (tp_pct + sl_pct), "score": ev / math.sqrt(max(hold_h, 1e-6))}
    except Exception:
        return None


def paper_edge_lines(e):
    q = 1 - e["pw"]
    return [f"P(win) calibrated {e['pw'] * 100:.1f}%   break-even {e['be_p'] * 100:.1f}%",
            f"  break-even = (SL + cost) / (TP + SL) = ({e['sl']:.2f} + {e['cost']:.2f}) / ({e['tp']:.2f} + {e['sl']:.2f})",
            f"EV = P*TP - (1-P)*SL - cost = {e['pw']:.3f}*{e['tp']:.2f} - {q:.3f}*{e['sl']:.2f} - {e['cost']:.2f}"
            f" = {e['ev']:+.3f}%  ({e['ev_r']:+.2f}R)",
            f"hold {e['hold_h']:.2f}h  ->  score = EV / sqrt(hold) = {e['score']:+.3f}"]


def paper_tf_stats(closed):
    out = {}
    for c in closed:
        o = out.setdefault(c["tf"], {"n": 0, "w": 0, "net": 0.0, "gw": 0.0, "gl": 0.0})
        o["n"] += 1
        o["net"] += c["net"]
        if c["net"] > 0:
            o["w"] += 1
            o["gw"] += c["net"]
        else:
            o["gl"] += abs(c["net"])
    return out


def paper_tf_blocked(closed, tf):
    o = paper_tf_stats(closed).get(tf)
    if not o or o["n"] < TF_MIN_TRADES:
        return False
    pf = o["gw"] / o["gl"] if o["gl"] > 0 else 9.9
    return o["net"] < 0 and pf < 0.9


def paper_fetch_bars(sym, start_ms):
    """Closed 1-minute candles from start_ms on (max ~6000 per call; the rest is fetched next cycle)."""
    rows, start = [], int(start_ms)
    for _ in range(6):
        b = _klines(sym, "1m", start, 1000)
        if not b:
            break
        rows += _to_rows(b)
        start = b[-1][0] + 1
        if len(b) < 1000:
            break
    now = int(time.time() * 1000)
    return [r for r in rows if r[0] + 60000 <= now]


def paper_fetch_price(sym):
    return sources.price(sym)


def paper_fetch_prices(syms):
    """Last prices of several coins in as few requests as possible."""
    return sources.prices(list(syms))


def _new_totals():
    return {"n": 0, "wins": 0, "gw": 0.0, "gl": 0.0, "fees": 0.0, "funding": 0.0, "max_dd": 0.0}


class PaperAccount:
    FILE = "paper_state.json"

    def __init__(self):
        self.lock = threading.RLock()
        st = load_json(self.FILE, {})
        if not isinstance(st, dict):
            st = {}
        self.cfg = dict(PAPER_DEFAULTS)
        self.cfg.update({k: v for k, v in (st.get("cfg") or {}).items() if k in PAPER_DEFAULTS})
        paper_clean_cfg(self.cfg)
        self.start = float(st.get("start", self.cfg["start_balance"]))
        self.wallet = float(st.get("wallet", self.start))
        self.positions = list(st.get("positions") or [])
        self.closed = list(st.get("closed") or [])[-PAPER_CAP_CLOSED:]
        self.eq_curve = list(st.get("eq_curve") or [self.wallet])
        self.peak = float(st.get("peak", self.wallet))
        self.halt = st.get("halt")
        self.day = st.get("day") or {"date": "", "start_eq": self.wallet, "trades": 0}
        self.auto = bool(st.get("auto", False))
        self.scanned = dict(st.get("scanned") or {})
        self.log = list(st.get("log") or [])[-60:]
        self.next_id = int(st.get("next_id", 1))
        self.tot = _new_totals()
        self.tot.update(st.get("tot") or {})
        self.thoughts = list(st.get("thoughts") or [])[-PAPER_CAP_THOUGHTS:]
        self.cands = list(st.get("cands") or [])[:10]
        self.fstate = dict(st.get("fstate") or {})

    # ---------------- persistence / helpers ----------------
    def save(self):
        with self.lock:
            # "mark" (latest price) changes every few seconds and is re-fetched on start-up: keeping it out of the
            # saved file means unchanged state is not re-uploaded to remote storage (saves the free Upstash quota).
            pos = [{k: v for k, v in p.items() if k != "mark"} for p in self.positions]
            save_json(self.FILE, {
                "cfg": self.cfg, "start": self.start, "wallet": self.wallet, "positions": pos,
                "closed": self.closed[-PAPER_CAP_CLOSED:], "eq_curve": self.eq_curve[-800:], "peak": self.peak,
                "halt": self.halt, "day": self.day, "auto": self.auto, "scanned": self.scanned,
                "log": self.log[-60:], "next_id": self.next_id, "tot": self.tot,
                "thoughts": self.thoughts[-PAPER_CAP_THOUGHTS:], "cands": self.cands[:10],
                "fstate": dict(sorted(self.fstate.items(), key=lambda kv: -kv[1].get("t", 0))[:24])})

    def note(self, msg):
        with self.lock:
            self.log.append(f"{utc_hm(time.time() * 1000)} {msg}")
            self.log = self.log[-60:]

    def think(self, kind, text):
        """One line of the bot's reasoning (shown in the BRAIN section)."""
        with self.lock:
            if self.thoughts and self.thoughts[-1].get("k") == kind and self.thoughts[-1].get("x") == text:
                return
            self.thoughts.append({"t": int(time.time() * 1000), "k": kind, "x": text})
            self.thoughts = self.thoughts[-PAPER_CAP_THOUGHTS:]
        cb = getattr(self, "on_think", None)         # live feed hook (set by PaperRunner)
        if cb:
            try:
                cb(kind, text)
            except Exception:
                pass

    def set_filters(self, sym, tf, side, items, atr=0.0, cost_atr=0.0):
        with self.lock:
            self.fstate[f"{sym}|{tf}"] = {"t": int(time.time() * 1000), "side": side, "items": items,
                                          "atr": atr, "cost_atr": cost_atr}
            if len(self.fstate) > 30:
                old = sorted(self.fstate.items(), key=lambda kv: kv[1].get("t", 0))[:len(self.fstate) - 30]
                for k, _ in old:
                    self.fstate.pop(k, None)

    def set_cands(self, items):
        with self.lock:
            keep = {(c["sym"], c["tf"]) for c in items}
            old = [c for c in self.cands if (c["sym"], c["tf"]) not in keep]
            self.cands = (items + old)[:10]

    def set_cfg(self, new):
        with self.lock:
            self.cfg.update({k: v for k, v in new.items() if k in PAPER_DEFAULTS})
            paper_clean_cfg(self.cfg)
            self.save()

    @staticmethod
    def _unreal(p):
        mark = p.get("mark") or p["entry"]
        return p["side"] * p["qty"] * (mark - p["entry"]) - p["funding"]

    def margin_used(self):
        return sum(p["margin"] for p in self.positions)

    def equity(self):
        return self.wallet + sum(self._unreal(p) for p in self.positions)

    def _roll_day(self):
        today = time.strftime("%Y-%m-%d", time.gmtime())
        if self.day.get("date") != today:
            self.day = {"date": today, "start_eq": self.equity(), "trades": 0}
            if self.halt and self.halt.get("kind") == "daily":
                self.halt = None

    def _check_halts(self):
        eq = self.equity()
        self.peak = max(self.peak, eq)
        if self.peak > 0:
            self.tot["max_dd"] = max(self.tot.get("max_dd", 0.0), (self.peak - eq) / self.peak * 100)
        if self.halt:
            return
        if self.peak > 0 and (self.peak - eq) / self.peak * 100 >= self.cfg["max_dd"]:
            self.halt = {"kind": "dd", "msg": f"max drawdown {self.cfg['max_dd']:g}% reached - press RESUME"}
            self.note("HALT: " + self.halt["msg"])
            return
        se = float(self.day.get("start_eq") or 0)
        if se > 0 and (se - eq) / se * 100 >= self.cfg["daily_loss"]:
            self.halt = {"kind": "daily", "msg": f"daily loss limit {self.cfg['daily_loss']:g}% reached - resumes next UTC day"}
            self.note("HALT: " + self.halt["msg"])

    def can_open(self, sym):
        with self.lock:
            self._roll_day()
            self._check_halts()
            if self.halt:
                return False, "halted: " + self.halt["msg"]
            if any(p["sym"] == sym for p in self.positions):
                return False, f"position already open on {sym}"
            if len(self.positions) >= int(self.cfg["max_open"]):
                return False, "max open positions reached"
            if int(self.day.get("trades", 0)) >= int(self.cfg["max_trades_day"]):
                return False, "max trades per day reached"
            return True, ""

    # ---------------- opening ----------------
    def open_from_signal(self, sym, mode_key, mode, risk_key, r, ref_price=None, late_ok=False):
        """Open a simulated position from a predict_now() result. Returns (position, '') or (None, reason)."""
        with self.lock:
            side = int(r.get("side") or 0)
            if not side:
                return None, "no signal"
            ok, why = self.can_open(sym)
            if not ok:
                return None, why
            cfg, tfm = self.cfg, TF_MS[mode["tf"]]
            now = int(time.time() * 1000)
            exit_ms = int(r["t"]) + mode["hz"] * tfm
            # Match Kivy v22 paper: allow until 2 min before horizon end
            if now >= exit_ms - 120000:
                return None, "signal horizon is already over"
            # Kivy used 0.5*horizon when late_ok else max(2min, 0.25*tf). We keep a wider window so
            # slow hosts still enter; late_ok (SCAN NOW / TRADE LAST) uses the full horizon.
            max_late = mode["hz"] * tfm if late_ok else max(180000, int(0.6 * mode["hz"] * tfm))
            if cfg.get("f_stale", True) and now - int(r["t"]) > max_late:
                return None, "signal is stale (entry would come too late)"
            sig_px = float(r["price"])
            # Kivy: no "price already moved against / half TP" gate — that was blocking most entries on web
            ref = float(ref_price) if ref_price and abs(float(ref_price) / sig_px - 1) < 0.03 else sig_px
            slip = cfg["slip_bps"] / 1e4
            sslip = slip * cfg["stop_slip_mult"]
            taker = cfg["taker_fee"] / 100.0
            entry = ref * (1 + side * slip)
            sl_dist, tp_dist = abs(sig_px - float(r["sl"])), abs(float(r["tp"]) - sig_px)
            if sl_dist <= 0 or tp_dist <= 0:
                return None, "invalid stop/target distance"
            sl, tp = entry - side * sl_dist, entry + side * tp_dist
            lev, mmr = float(cfg["leverage"]), cfg["mmr"] / 100.0
            if 1.0 / lev - mmr <= 0:
                return None, "maintenance margin is too high for this leverage"
            liq = paper_liq_price(entry, side, lev, mmr)
            if cfg.get("f_liq", True) and abs(entry - liq) < 1.10 * sl_dist:
                return None, (f"leverage {lev:g}x too high: liquidation {fmt_price(liq)} is too close to "
                              f"stop {fmt_price(sl)}")
            eq = self.equity()
            avail = self.wallet - self.margin_used()
            risk_amt = per_unit = None
            if cfg["size_mode"] == "margin":
                qty = eq * cfg["margin_pct"] / 100.0 * lev / entry
            else:
                risk_amt = eq * PROFILES[risk_key]["risk"]
                per_unit = sl_dist + entry * sslip + entry * taker + sl * taker      # loss per unit if the stop hits
                qty = risk_amt / per_unit
            qty = min(qty, avail * 0.98 / (entry * (1.0 / lev + taker)))              # margin + entry fee must fit
            qty = math.floor(qty * 1e6) / 1e6
            notional = qty * entry
            if qty <= 0 or notional < cfg["min_notional"]:
                return None, f"position too small ({notional:.2f} USDT is below the minimum notional)"
            margin, entry_fee = notional / lev, notional * taker
            self.wallet -= entry_fee
            self.tot["fees"] = self.tot.get("fees", 0.0) + entry_fee
            self.day["trades"] = int(self.day.get("trades", 0)) + 1
            pos = {"id": self.next_id, "sym": sym, "side": side, "qty": qty, "entry": entry, "sl": sl, "tp": tp,
                   "liq": liq, "lev": lev, "margin": margin, "notional": notional, "entry_fee": entry_fee,
                   "t_open": now, "exit_ms": exit_ms, "next_t": (now // 60000 + 1) * 60000, "fund_t": now,
                   "funding": 0.0, "mark": entry, "tf": mode["tf"], "hz": mode["hz"], "name": mode["name"],
                   "mode": mode_key, "risk_key": risk_key,
                   "p_win": r.get("p_up") if side == 1 else r.get("p_dn"), "er": r.get("er")}
            edge = paper_edge(r, PROFILES[risk_key], mode, cfg)
            pos["r_dist"], pos["exit0"], pos["best"] = sl_dist, exit_ms, entry
            pos["calc"] = {"eq": eq, "risk_amt": risk_amt, "per_unit": per_unit, "sl_dist": sl_dist, "tp_dist": tp_dist,
                           "sslip": sslip, "taker": taker, "mmr": mmr, "risk_pct": PROFILES[risk_key]["risk"] * 100,
                           "size_mode": cfg["size_mode"], "edge": edge}
            self.next_id += 1
            self.positions.append(pos)
            self.note(f"OPEN {'LONG' if side == 1 else 'SHORT'} {sym.split('/')[0]} {lev:g}x at {fmt_price(entry)}")
            why_txt = ""
            if edge:
                why_txt = (f" | P(win) {edge['pw'] * 100:.0f}% > break-even {edge['be_p'] * 100:.0f}%"
                           f" | EV {edge['ev']:+.2f}% | hold {edge['hold_h']:.1f}h")
            self.think("OPEN", f"{sym.split('/')[0]} {'LONG' if side == 1 else 'SHORT'} {mode['tf']} at {fmt_price(entry)}"
                               f" | stop {fmt_price(sl)} target {fmt_price(tp)}{why_txt}")
            self.save()
            return pos, ""

    # ---------------- managing / closing ----------------
    def _finalize(self, pos, res):
        self.wallet += res["realized"]
        self.positions = [p for p in self.positions if p["id"] != pos["id"]]
        net = res["realized"] - pos["entry_fee"]
        rec = {"id": pos["id"], "sym": pos["sym"], "side": pos["side"], "lev": pos["lev"], "tf": pos["tf"],
               "name": pos["name"], "entry": pos["entry"], "exit": res["px"], "qty": pos["qty"],
               "notional": pos["notional"], "margin": pos["margin"], "reason": res["reason"],
               "gross": res["gross"], "fees": pos["entry_fee"] + res["exit_fee"], "funding": pos["funding"],
               "net": net, "roe": net / pos["margin"] * 100 if pos["margin"] else 0.0,
               "t_open": pos["t_open"], "t_close": res["t_close"], "risk_key": pos["risk_key"]}
        self.closed.append(rec)
        self.closed = self.closed[-PAPER_CAP_CLOSED:]
        t = self.tot
        t["n"] = t.get("n", 0) + 1
        if net > 0:
            t["wins"] = t.get("wins", 0) + 1
            t["gw"] = t.get("gw", 0.0) + net
        else:
            t["gl"] = t.get("gl", 0.0) + abs(net)
        t["fees"] = t.get("fees", 0.0) + res["exit_fee"]
        t["funding"] = t.get("funding", 0.0) + pos["funding"]
        self.eq_curve.append(self.wallet)
        self.note(f"CLOSE {pos['sym'].split('/')[0]} {res['reason']} net {net:+.2f}")
        cal = pos.get("calc") or {}
        ra, edge = cal.get("risk_amt"), cal.get("edge")
        self.think("CLOSE", f"{pos['sym'].split('/')[0]} {'LONG' if pos['side'] == 1 else 'SHORT'} {pos['tf']} closed by "
                            f"{res['reason']}: net {net:+.2f} USDT"
                            + (f" = {net / ra:+.2f}R" if ra else "")
                            + (f" | {net / pos['notional'] * 100:+.2f}% of position size" if pos.get("notional") else "")
                            + (f" | expected EV was {edge['ev']:+.2f}% of price" if edge else ""))
        return rec

    def update(self, fetch_bars, fetch_price, fund):
        """Pull new 1-minute candles for every open position and apply exits. Network calls run outside the lock."""
        with self.lock:
            todo = [(p["id"], p["sym"], p["next_t"]) for p in self.positions]
        fetched, errs = {}, []
        for pid, sym, nt in todo:
            try:
                fetched[pid] = fetch_bars(sym, nt)
            except Exception as e:
                errs.append(f"{sym}: {type(e).__name__}")
        prices = {}
        for sym in {s for _, s, _ in todo}:
            try:
                prices[sym] = fetch_price(sym)
            except Exception:
                pass
        done = []
        with self.lock:
            for pid, bars in fetched.items():
                pos = next((p for p in self.positions if p["id"] == pid), None)
                if pos is None:
                    continue
                res = paper_step(pos, bars, self.cfg, (fund or {}).get(pos["sym"]))
                for m in pos.pop("ev", []):
                    self.think("MANAGE", f"{pos['sym'].split('/')[0]} {'LONG' if pos['side'] == 1 else 'SHORT'}: {m}")
                if res:
                    done.append(self._finalize(pos, res))
            for p in self.positions:
                px = prices.get(p["sym"])
                if px and px > 0:
                    p["mark"] = px
            self._roll_day()
            self._check_halts()
            self.save()
        if errs:
            self.note("data error: " + ", ".join(errs[:3]))
        return done

    def close_all(self, prices):
        """Manual close at the latest mark with taker fee and slippage."""
        out = []
        with self.lock:
            slip, taker = self.cfg["slip_bps"] / 1e4, self.cfg["taker_fee"] / 100.0
            for pos in list(self.positions):
                px = (prices or {}).get(pos["sym"]) or pos.get("mark") or pos["entry"]
                res = paper_close_calc(pos, px * (1 - pos["side"] * slip), "MANUAL", taker, int(time.time() * 1000))
                out.append(self._finalize(pos, res))
            self._check_halts()
            self.save()
        return out

    def resume(self):
        with self.lock:
            self.halt = None
            self.peak = self.equity()
            self.note("RESUME")
            self.save()

    def reset(self):
        with self.lock:
            self.start = float(self.cfg["start_balance"])
            self.wallet, self.positions, self.closed = self.start, [], []
            self.eq_curve, self.peak, self.halt = [self.start], self.start, None
            self.day = {"date": "", "start_eq": self.start, "trades": 0}
            self.tot, self.log = _new_totals(), []
            self.thoughts, self.cands, self.fstate = [], [], {}
            self.note("RESET")
            self.save()

    def summary(self):
        with self.lock:
            eq = self.equity()
            t = self.tot
            n = int(t.get("n", 0))
            gw, gl = t.get("gw", 0.0), t.get("gl", 0.0)
            pf = (gw / gl) if gl > 0 else (float("inf") if gw > 0 else None)
            mu = self.margin_used()
            return dict(equity=eq, wallet=self.wallet, unreal=eq - self.wallet, margin=mu,
                        avail=self.wallet - mu, ret=(eq / self.start - 1) * 100 if self.start else 0.0,
                        n=n, win=(t.get("wins", 0) / n * 100) if n else None, pf=pf,
                        dd=t.get("max_dd", 0.0), fees=t.get("fees", 0.0), funding=t.get("funding", 0.0))


def paper_fmt_open(p):
    coin = p["sym"].split("/")[0]
    return (f"📄 PAPER OPEN {'LONG' if p['side'] == 1 else 'SHORT'} {coin} x{p['lev']:g}\n"
            f"Entry {fmt_price(p['entry'])} | Stop {fmt_price(p['sl'])} | Target {fmt_price(p['tp'])} | "
            f"Liq {fmt_price(p['liq'])}\n"
            f"Size {p['notional']:,.0f} USDT (margin {p['margin']:,.2f}) | horizon {p['name']}\n"
            "Simulation only. Not financial advice.")


def paper_fmt_close(c):
    coin = c["sym"].split("/")[0]
    return (f"📄 PAPER CLOSE {'LONG' if c['side'] == 1 else 'SHORT'} {coin} x{c['lev']:g} - {c['reason']}\n"
            f"{fmt_price(c['entry'])} -> {fmt_price(c['exit'])} | net {c['net']:+,.2f} USDT ({c['roe']:+.1f}% ROE)\n"
            f"fees {c['fees']:.2f} | funding {c['funding']:+.3f}\n"
            "Simulation only. Not financial advice.")


