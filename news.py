"""News + social sentiment engine (ported unchanged from the app's v19 SENTIMENT tab, no Kivy).
Free sources: RSS, CryptoCompare, Reddit, public Telegram channels, Fear&Greed. Optional: X API.
Word-list heuristic, NOT a proven edge."""
import re, time, math, json, hashlib, email.utils, html as _html
import urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import requests
from core import SYMBOLS


# ======================================================================
#  NEWS + SOCIAL SENTIMENT ENGINE (v19)
#  Free sources (no API key): RSS, CryptoCompare news, Reddit, public
#  Telegram channels, Fear&Greed.  Optional: X API.
#  Analysis is a weighted lexicon model (negation, hedging, intensity,
#  per-coin clause attribution). It is a heuristic, NOT a proven edge.
# ======================================================================
NEWS_MAX_AGE = 48 * 3600
NEWS_CAP = 250
NEWS_HALF_LIFE = 6 * 3600
NEWS_SHOWN = 60
SRC_W = {"news": 1.0, "cc": 1.0, "telegram": 0.8, "x": 0.8, "reddit": 0.6}
MAIN_COINS = [s.split("/")[0] for s in SYMBOLS]
SIG_TH = 0.25                       # |score| above this = BULLISH / BEARISH
_UA = {"User-Agent": "Mozilla/5.0 (CryptoMLLab/19)"}

DEFAULT_RSS = "\n".join([
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://decrypt.co/feed",
    "https://bitcoinmagazine.com/feed",
    "https://cryptoslate.com/feed/",
    "https://u.today/rss",
    "https://www.newsbtc.com/feed/",
    "https://bitcoinist.com/feed/",
    "https://www.theblock.co/rss.xml",
])
DEFAULT_X_USERS = "\n".join(["VitalikButerin", "cz_binance", "brian_armstrong", "aantonop", "DocumentingBTC", "BitcoinMagazine", "CoinDesk", "WuBlockchain", "DeItaone", "CryptoHayes", "SatoshiFlipper", "TheCryptoDog", "CryptoKaleo", "CryptoMichNL", "Pentosh1", "CryptoCapo_", "CryptoTony__", "AltcoinDailyio", "WatcherGuru", "glassnode"])
DEFAULT_TG = "\n".join(["binance_announcements", "whale_alert_io"])


def news_defaults():
    return {"rss": DEFAULT_RSS, "tg": DEFAULT_TG, "cc": True, "reddit": True}


# ---------------------------- coin detection --------------------------
# (case-insensitive names, case-sensitive ambiguous tickers)
_COINS = {
    "BTC": (r"bitcoin|btc|xbt", ""),
    "ETH": (r"ethereum|ether|eth", ""),
    "BNB": (r"bnb|binance coin|bnb chain", ""),
    "SOL": (r"solana", "SOL"),
    "XRP": (r"xrp|ripple", ""),
    "DOGE": (r"dogecoin", ""),
    "ADA": (r"cardano", "ADA"),
    "TON": (r"toncoin", "TON"),
    "AVAX": (r"avalanche|avax", ""),
    "LINK": (r"chainlink", "LINK"),
    "TRX": (r"tron|trx", ""),
    "DOT": (r"polkadot", "DOT"),
    "LTC": (r"litecoin|ltc", ""),
    "SHIB": (r"shiba inu|shib", ""),
}
_COIN_RE = {}
for _c, (_names, _strict) in _COINS.items():
    _cash = _c.lower()
    _p = r"(?<![A-Za-z0-9$])(?:%s)(?![A-Za-z0-9])" % _names
    _cp = re.compile(_p, re.I)
    _sp = re.compile(r"(?<![A-Za-z0-9$])(?:%s)(?![A-Za-z0-9])" % _strict) if _strict else None
    _kp = re.compile(r"\$" + _cash + r"(?![A-Za-z0-9])", re.I)
    _COIN_RE[_c] = (_cp, _sp, _kp)
_MKT_RE = re.compile(r"crypto(?:currenc\w*)?|altcoins?|digital assets?|stablecoins?|\bdefi\b", re.I)
_PRICE_RE = re.compile(r"\bprice|market cap|trading|\betf\b|liquidat|resistance|rally|volume|\bath\b", re.I)


def find_coins(text):
    """Coin codes in order of first appearance."""
    found = []
    for c, (cp, sp_, kp) in _COIN_RE.items():
        pos = []
        for rx in (cp, sp_, kp):
            if rx is not None:
                m = rx.search(text)
                if m:
                    pos.append(m.start())
        if pos:
            found.append((min(pos), c))
    return [c for _, c in sorted(found)]


# ---------------------------- lexicon ---------------------------------
def _mk(d):
    out = {}
    for words, v in d:
        for w in words.split():
            out[w] = v
    return out


LEX1 = _mk([
    # bullish
    ("soar", 3), ("surge rally jump pump boom moon", 2), ("breakout", 2.5), ("ath", 3), ("bullish", 2),
    ("bull climb upgrade approval approve adoption inflow accumulate accumulation rebound recover recovery "
     "outperform uptrend boost bounce reclaim surpass optimism optimistic dovish", 1.5),
    ("rise rose gain higher buy bought milestone partnership strong stronger strength positive win easing "
     "stimulus exceed", 1), ("record", 0.8), ("launch integrate", 0.4),
    # bearish
    ("crash plunge plummet collapse bankrupt bankruptcy insolvent insolvency hack stolen theft breach", -3),
    ("tumble selloff exploit fraud ban crackdown panic capitulation depeg", -2.5),
    ("slump dump liquidation liquidate scam lawsuit sue bearish sink shutdown", -2),
    ("drop correction downtrend outflow fear slide hawkish tariff sanction probe investigation downgrade "
     "pessimism fud halt suspend freeze layoffs reject", -1.5),
    ("fall fell decline loss weakness negative panic bear", -1.2),
    ("delay warn warning slip lose weak lower sell selling uncertainty concern", -1),
    ("sold", -0.8), ("risk", -0.4),
])
PHRASES = {
    "all time high": 3, "record high": 3, "all time low": -3, "record low": -3,
    "rate cut": 1.5, "rate cuts": 1.5, "rate hike": -1.5, "rate hikes": -1.5,
    "etf approval": 3, "etf approved": 3, "etf inflow": 2.5, "etf inflows": 2.5,
    "etf outflow": -2.5, "etf outflows": -2.5, "short squeeze": 2, "long squeeze": -2,
    "rug pull": -3, "sell off": -2.5, "break out": 2, "break down": -2, "bull run": 2.5,
    "bear market": -2, "bull market": 2, "strategic reserve": 2.5, "go to zero": -3,
    "mass adoption": 2, "sec sues": -2.5, "sec charges": -2.5, "sec lawsuit": -2.5,
    "sec approves": 2.5, "buy the dip": 1, "double top": -1.5, "death cross": -2,
    "golden cross": 2, "margin call": -2, "wiped out": -2.5, "wipes out": -2.5,
}
NEGATORS = {"not", "no", "never", "without", "fails", "failed", "fail", "unlikely", "wont", "won't",
            "isn't", "isnt", "doesn't", "didn't", "cannot", "can't", "cant", "hardly",
            "avoid", "avoids", "avoided", "averts", "averted", "avert"}
HEDGES = {"may", "might", "could", "maybe", "rumor", "rumour", "rumored", "reportedly",
          "speculation", "potential", "possible", "expected", "predicts", "prediction", "if"}
INTENS = {"sharply": 1.3, "massive": 1.3, "huge": 1.3, "steep": 1.3, "strongly": 1.3,
          "heavily": 1.3, "significant": 1.2, "significantly": 1.2, "extreme": 1.3}
_TOK = re.compile(r"[a-z0-9']+")
_CLAUSE = re.compile(r"(;|\bbut\b|\bwhile\b|\bwhereas\b|\bas\b|\bhowever\b|\bdespite\b|\balthough\b)", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+|\n+| \| ")


def _lex(tok):
    v = LEX1.get(tok)
    if v is not None:
        return v
    if len(tok) < 5:
        return None
    for suf, rep in (("ies", "y"), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("es", ""), ("s", ""), ("d", "")):
        if tok.endswith(suf) and len(tok) > len(suf) + 2:
            st = tok[:-len(suf)] + rep
            v = LEX1.get(st)
            if v is None and len(st) > 2 and st[-1] == st[-2]:
                v = LEX1.get(st[:-1])
            if v is not None:
                return v
    return None


def _score_clause(text):
    """-> (score, [(abs, word, signed), ...])"""
    toks = _TOK.findall(text.lower().replace("-", " "))
    n, i = len(toks), 0
    score, hits = 0.0, []
    neg = 0
    boost, boost_left = 1.0, 0
    hedge = False
    while i < n:
        t = toks[i]
        if t in HEDGES:
            hedge = True
        if t in NEGATORS:
            neg, i = 3, i + 1
            continue
        if t in INTENS:
            boost, boost_left = INTENS[t], 2
            i += 1
            continue
        v, used, word = None, 1, t
        for k in (3, 2):
            if i + k <= n:
                ph = " ".join(toks[i:i + k])
                if ph in PHRASES:
                    v, used, word = PHRASES[ph], k, ph
                    break
        if v is None:
            v = _lex(t)
        if v is not None:
            if neg > 0:
                v = -0.7 * v
            if boost_left > 0:
                v *= boost
            score += v
            hits.append((abs(v), word, v))
        neg = max(0, neg - used)
        boost_left = max(0, boost_left - used)
        i += used
    if not score:
        return 0.0, hits
    score = max(-6.0, min(6.0, score))
    if hedge:
        score *= 0.6
    s = text.strip()
    if s.endswith("?") or toks[:1] == ["will"]:
        score *= 0.5
    pcts = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s?%", text) if float(x) <= 100]
    if pcts:
        score *= 1 + min(1.0, max(pcts) / 15.0)
    return score, hits


def analyze_item(it):
    """Per-coin signal for one news item / post.
    -> {"coins": {COIN: {"s": -1..1, "why": [words]}}, "raw": float, "relevant": bool}"""
    title = it.get("title") or ""
    body = (it.get("body") or "")[:700]
    full = title + " " + body
    title_coins = find_coins(title)
    default = title_coins or find_coins(full)
    if not default and _MKT_RE.search(full):
        default = ["MARKET"]
    segs = [(title, 1.5)]
    tl = title.lower().strip()
    for s in _SENT.split(body)[:6]:
        sl = s.lower().strip()
        if len(sl) < 8 or (tl and (sl in tl or tl[:40] in sl)):
            continue
        segs.append((s, 1.0))
    raw_by, why, total = {}, {}, 0.0
    for text, w in segs:
        parts = _CLAUSE.split(text)
        mod, k = 1.0, 0
        while k < len(parts):
            clause = parts[k]
            sc, hits = _score_clause(clause)
            if sc:
                coins = find_coins(clause) or default
                total += w * mod * sc
                for c in coins:
                    raw_by[c] = raw_by.get(c, 0.0) + w * mod * sc
                    why.setdefault(c, []).extend(hits)
            if k + 1 < len(parts):
                mk = parts[k + 1].lower()
                mod = 0.3 if mk in ("despite", "although") else 1.0
            k += 2
    coins = {}
    for c in default + [c for c in raw_by if c not in default]:
        raw = raw_by.get(c, 0.0)
        if raw == 0.0 and c not in title_coins:
            continue
        seen, words = set(), []
        for _, wd, _v in sorted(why.get(c, []), key=lambda x: -x[0]):
            if wd not in seen:
                seen.add(wd)
                words.append(wd)
        coins[c] = {"s": math.tanh(raw / 3.0), "why": words[:3]}
    relevant = bool(coins) and (any(abs(d["s"]) >= 0.05 for d in coins.values()) or bool(_PRICE_RE.search(full)))
    return {"coins": coins, "raw": total, "relevant": relevant}


def sentiment_label(text):
    """Backward-compatible Positive / Negative / Neutral label."""
    v = analyze_item({"title": text or "", "body": ""})["raw"]
    return "Positive" if v > 0.5 else "Negative" if v < -0.5 else "Neutral"


def sig_label(s, th=SIG_TH):
    return "BULLISH" if s >= th else "BEARISH" if s <= -th else "NEUTRAL"


def aggregate_signals(pairs, now=None):
    """pairs = [(item, analysis)] -> {coin: dict(score, n, bull, bear)}; recent + trusted sources count more,
    and the score is shrunk toward 0 when there is little evidence."""
    now = now or time.time()
    acc = {}
    for it, an in pairs:
        if not an["relevant"]:
            continue
        age = max(0.0, now - it.get("ts", now))
        w = SRC_W.get(it.get("kind"), 0.7) * (0.5 ** (age / NEWS_HALF_LIFE))
        for c, d in an["coins"].items():
            a = acc.setdefault(c, [0.0, 0.0, 0, 0, 0])
            a[0] += w * d["s"]
            a[1] += w
            a[2] += 1
            a[3] += d["s"] >= SIG_TH
            a[4] += d["s"] <= -SIG_TH
    return {c: dict(score=a[0] / (a[1] + 1.0), n=a[2], bull=a[3], bear=a[4]) for c, a in acc.items()}


# ---------------------------- fetching --------------------------------
def _clean(t):
    t = re.sub(r"<(script|style).*?</\1>", " ", t or "", flags=re.S | re.I)
    t = re.sub(r"<br\s*/?>", " ", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", _html.unescape(t)).strip()


def _parse_ts(s):
    if not s:
        return None
    s = str(s).strip()
    try:
        d = email.utils.parsedate_to_datetime(s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.timestamp()
    except Exception:
        pass
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.timestamp()
    except Exception:
        return None


def _mk_item(kind, src, title, body, url, ts):
    title = _clean(title)
    key = (url or title).encode("utf-8", "ignore")
    return {"id": hashlib.md5(key).hexdigest()[:12], "kind": kind, "src": src, "title": title[:300],
            "body": _clean(body)[:500], "url": url or "", "ts": float(ts or time.time())}


def parse_feed(xml_bytes, src):
    root = ET.fromstring(xml_bytes)
    out = []
    for node in root.iter():
        if node.tag.split("}")[-1] not in ("item", "entry"):
            continue
        d = {}
        for c in node:
            d[c.tag.split("}")[-1]] = c
        title = d["title"].text if "title" in d else ""
        body = ""
        for k in ("encoded", "description", "summary", "content"):
            if k in d and d[k].text:
                body = d[k].text
                break
        link = ""
        if "link" in d:
            link = (d["link"].text or d["link"].get("href") or "").strip()
        ts = None
        for k in ("pubDate", "published", "updated", "date"):
            if k in d:
                ts = _parse_ts(d[k].text)
                if ts:
                    break
        if title:
            out.append(_mk_item("news", src, title, body, link, ts))
    return out[:40]


def fetch_rss(url):
    r = requests.get(url, headers=_UA, timeout=12)
    r.raise_for_status()
    return parse_feed(r.content, urllib.parse.urlparse(url).netloc.replace("www.", ""))


def fetch_cryptocompare():
    r = requests.get("https://min-api.cryptocompare.com/data/v2/news/?lang=EN", headers=_UA, timeout=12)
    r.raise_for_status()
    data = r.json().get("Data") or []
    if not isinstance(data, list):
        return []
    return [_mk_item("cc", (d.get("source_info") or {}).get("name") or d.get("source") or "cryptocompare",
                     d.get("title", ""), d.get("body", ""), d.get("url", ""), d.get("published_on"))
            for d in data[:50] if d.get("title")]


def fetch_reddit():
    subs = "CryptoCurrency+Bitcoin+ethereum+CryptoMarkets"
    r = requests.get(f"https://www.reddit.com/r/{subs}/hot.json?limit=40&raw_json=1", headers=_UA, timeout=12)
    r.raise_for_status()
    out = []
    for ch in r.json()["data"]["children"]:
        d = ch["data"]
        if d.get("stickied") or d.get("score", 0) < 10:
            continue
        out.append(_mk_item("reddit", "r/" + d.get("subreddit", "reddit"), d.get("title", ""),
                            d.get("selftext", "")[:400], "https://www.reddit.com" + d.get("permalink", ""),
                            d.get("created_utc")))
    return out


def fetch_telegram(channel):
    r = requests.get("https://t.me/s/" + urllib.parse.quote(channel), headers=_UA, timeout=12)
    r.raise_for_status()
    out = []
    for blk in r.text.split("tgme_widget_message_wrap")[1:]:
        post = re.search(r'data-post="([^"]+)"', blk)
        txt = re.search(r'tgme_widget_message_text[^>]*>(.*?)</div>', blk, re.S)
        tm = re.search(r'<time[^>]*datetime="([^"]+)"', blk)
        if not txt:
            continue
        text = _clean(txt.group(1))
        if len(text) < 20:
            continue
        out.append(_mk_item("telegram", "tg/" + channel, text[:300], text[300:700],
                            "https://t.me/" + post.group(1) if post else "", _parse_ts(tm.group(1)) if tm else None))
    return out[-15:]


def fetch_x_items(token, users):
    out = []
    for p in fetch_x_posts(token, users):
        if p.get("error") or not p.get("text"):
            continue
        out.append(_mk_item("x", "@" + p["username"], p["text"], "", p.get("url", ""), _parse_ts(p.get("created_at"))))
    return out


def fetch_fng():
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1", headers=_UA, timeout=10)
        d = r.json()["data"][0]
        return f"Fear&Greed {d['value']} ({d['value_classification']})"
    except Exception:
        return ""


def fetch_news_all(cfg, x_token="", x_users=()):
    jobs = []
    for u in [x.strip() for x in str(cfg.get("rss", "")).splitlines() if x.strip().startswith("http")][:20]:
        jobs.append((urllib.parse.urlparse(u).netloc.replace("www.", ""), lambda u=u: fetch_rss(u)))
    if cfg.get("cc"):
        jobs.append(("cryptocompare", fetch_cryptocompare))
    if cfg.get("reddit"):
        jobs.append(("reddit", fetch_reddit))
    for ch in [x.strip().lstrip("@") for x in str(cfg.get("tg", "")).splitlines() if x.strip()][:10]:
        jobs.append(("tg/" + ch, lambda ch=ch: fetch_telegram(ch)))
    if x_token and x_users:
        jobs.append(("X", lambda: fetch_x_items(x_token, list(x_users))))
    items, errs, ok = [], [], 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [(lab, ex.submit(fn)) for lab, fn in jobs]
        for lab, f in futs:
            try:
                items += f.result(timeout=60)
                ok += 1
            except Exception as e:
                errs.append(f"{lab}: {type(e).__name__}")
    return items, ok, len(jobs), errs


def _title_set(it):
    return set(w for w in re.findall(r"[a-z0-9]+", (it.get("title") or "").lower()) if len(w) > 3)


def merge_news(old, new, now=None):
    now = now or time.time()
    pool = sorted([i for i in list(old) + list(new) if isinstance(i, dict) and i.get("title")],
                  key=lambda i: i.get("ts", 0))
    ids, kept, sets = set(), [], []
    for it in pool:
        if it["id"] in ids or now - it.get("ts", 0) > NEWS_MAX_AGE:
            continue
        ts = _title_set(it)
        if len(ts) >= 4 and any(len(ts & o) / len(ts | o) >= 0.7 for o in sets if len(o) >= 4):
            continue
        ids.add(it["id"])
        kept.append(it)
        sets.append(ts)
    kept.sort(key=lambda i: -i.get("ts", 0))
    return kept[:NEWS_CAP]


def ago(ts):
    d = max(0, time.time() - ts)
    if d < 3600:
        return f"{int(d // 60)}m ago"
    if d < 86400:
        return f"{int(d // 3600)}h ago"
    return f"{int(d // 86400)}d ago"



def x_api_get(url, token):
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token, "User-Agent": "CryptoMLLab/19"})
    with urllib.request.urlopen(req, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))

def fetch_x_posts(token, usernames):
    """Use only official X API v2 endpoints; one latest-post lookup per account."""
    results = []
    for username in usernames[:20]:
        username = username.strip().lstrip("@").strip()
        if not username:
            continue
        try:
            q = urllib.parse.urlencode({"user.fields": "name,username", "max_results": "1"})
            user_data = x_api_get("https://api.x.com/2/users/by/username/" + urllib.parse.quote(username) + "?" + q, token)
            user = user_data.get("data") or {}
            if not user.get("id"):
                results.append({"username": username, "error": "Account not found or API access was denied."})
                continue
            q = urllib.parse.urlencode({"max_results": "5", "tweet.fields": "created_at,entities"})
            posts = x_api_get("https://api.x.com/2/users/" + urllib.parse.quote(str(user["id"])) + "/tweets?" + q, token)
            post = next((p for p in posts.get("data", []) if not p.get("referenced_tweets")), None)
            if not post:
                results.append({"username": username, "error": "No recent public post was found."})
                continue
            text = post.get("text", "")
            entities = post.get("entities", {})
            symbols = sorted(set(x.get("tag", "").upper() for x in entities.get("cashtags", []) if x.get("tag")))
            results.append({"username": username, "name": user.get("name", username), "text": text,
                            "created_at": post.get("created_at"), "symbols": symbols,
                            "sentiment": sentiment_label(text), "url": "https://x.com/" + username + "/status/" + str(post["id"])})
        except Exception as e:
            results.append({"username": username, "error": f"{type(e).__name__}: {str(e)[:180]}"})
        time.sleep(0.15)
    return results

