"""Telegram settings + persistent outbox (server version of the app's SETTINGS tab and tg_send_async).
Token/chat can come from env vars TELEGRAM_TOKEN / TELEGRAM_CHAT_ID (recommended on Render) or from the
SETTINGS page (stored in lab_data/tg_settings.json). The token is NEVER sent back to the browser."""
import os, time, threading, logging
from core import load_json, save_json, tg_send, tg_find_chat_id, TelegramError, OUTBOX_TTL, safe_err

log = logging.getLogger("tg")


class Notifier:
    FILE, OUTBOX = "tg_settings.json", "telegram_outbox.json"

    def __init__(self):
        st = load_json(self.FILE, {})
        self.st = st if isinstance(st, dict) else {}
        ob = load_json(self.OUTBOX, [])
        self.outbox = ob if isinstance(ob, list) else []
        self.lock = threading.RLock()
        self.last_msg = ""
        self.last_sent = {}                      # (sym, mode) -> side, for "only when the signal changes"

    # ---- credentials ----
    def creds(self):
        tok = os.environ.get("TELEGRAM_TOKEN", "").strip() or str(self.st.get("token", "")).strip()
        chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip() or str(self.st.get("chat_id", "")).strip()
        return tok, chat

    def ready(self):
        t, c = self.creds()
        return bool(t and c)

    def public(self):
        tok, chat = self.creds()
        return {"has_token": bool(tok), "token_hint": ("..." + tok[-4:]) if len(tok) > 8 else "",
                "token_from_env": bool(os.environ.get("TELEGRAM_TOKEN")),
                "chat_id": chat, "auto": bool(self.st.get("auto")), "only": bool(self.st.get("only")),
                "news_alerts": bool(self.st.get("news_alerts")), "msg": self.last_msg,
                "queued": len(self.outbox)}

    def save(self, body):
        with self.lock:
            tok = str(body.get("token") or "").strip()
            if tok:                                   # blank = keep the stored token
                self.st["token"] = tok
            if "chat_id" in body:
                self.st["chat_id"] = str(body.get("chat_id") or "").strip()
            for k in ("auto", "only", "news_alerts"):
                if k in body:
                    self.st[k] = bool(body[k])
            save_json(self.FILE, self.st)

    def find_chat_id(self, token=""):
        tok = (token or "").strip() or self.creds()[0]
        cid = tg_find_chat_id(tok)
        if cid is None:
            raise RuntimeError("No chat found: send /start to your bot first, then try again")
        return str(cid)

    # ---- sending (queued, retried until the signal is stale) ----
    def send(self, text, ttl=OUTBOX_TTL):
        tok, chat = self.creds()
        if not tok or not chat:
            self.last_msg = "Set BOTH bot token and chat ID in SETTINGS, then SAVE."
            return False
        with self.lock:
            self.outbox.append({"chat_id": chat, "text": str(text), "created": time.time(), "ttl": ttl,
                                "attempts": 0, "next_attempt": 0})
            self.outbox = self.outbox[-200:]
            save_json(self.OUTBOX, self.outbox)
        return True

    def _step(self):
        tok, _ = self.creds()
        now = time.time()
        with self.lock:
            fresh = [i for i in self.outbox if now - float(i.get("created", now)) <= float(i.get("ttl", OUTBOX_TTL))]
            if len(fresh) != len(self.outbox):
                self.last_msg = f"Dropped {len(self.outbox) - len(fresh)} stale Telegram message(s): signals expire."
                self.outbox = fresh
                save_json(self.OUTBOX, self.outbox)
            item = next((i for i in self.outbox if float(i.get("next_attempt", 0)) <= now), None)
        if not item or not tok:
            return False
        try:
            tg_send(tok, item["chat_id"], item["text"])
            done, self.last_msg = True, "Sent to Telegram."
        except TelegramError as e:
            done = e.status is not None and 400 <= e.status < 500 and e.status != 429
            item["attempts"] = item.get("attempts", 0) + 1
            item["next_attempt"] = now + float(e.retry_after or min(300, 10 * item["attempts"]))
            self.last_msg = safe_err(e, tok)
        except Exception as e:
            done = False
            item["attempts"] = item.get("attempts", 0) + 1
            item["next_attempt"] = now + min(300, 10 * item["attempts"])
            self.last_msg = safe_err(e, tok)
        with self.lock:
            if done:
                self.outbox = [i for i in self.outbox if i is not item]
            save_json(self.OUTBOX, self.outbox)
        return True

    def loop(self):
        while True:
            try:
                busy = self._step()
            except Exception:
                log.exception("telegram outbox")
                busy = False
            time.sleep(0.5 if busy else 3)
