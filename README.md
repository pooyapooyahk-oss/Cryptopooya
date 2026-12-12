# Pooya Crypto Lab — نسخهٔ وب

تب‌ها: PREDICT، CANDLES، HISTORY، SETTINGS (تلگرام)، SENTIMENT، LIVE، PAPER.
فقط شبیه‌سازی است؛ هیچ سفارش واقعی ارسال نمی‌شود. توصیهٔ مالی نیست.

## اجرا روی Render
1. ریپو را به Render وصل کن (`render.yaml` تنظیمات را دارد؛ منطقه: Frankfurt).
2. در Environment این متغیرها را بگذار:
   - `APP_PASSWORD` — **حتماً**؛ بدون آن همه‌ی صفحه (از جمله RESET و تنظیمات تلگرام) برای همه باز است.
   - `UPSTASH_REDIS_REST_URL` و `UPSTASH_REDIS_REST_TOKEN` — برای اینکه تاریخچه، حساب paper و تنظیمات با هر دیپلوی پاک نشوند (Upstash رایگان).
   - اختیاری: `TELEGRAM_TOKEN`، `TELEGRAM_CHAT_ID`، `X_BEARER_TOKEN`.
3. پلن free بعد از ~۱۵ دقیقه بی‌بازدید می‌خوابد. برنامه روی Render خودش هر ۱۰ دقیقه `/health` را صدا می‌زند تا بیدار بماند (با `KEEP_ALIVE=0` خاموش می‌شود). برای اطمینان بیشتر می‌توانی UptimeRobot را هم روی `/health` بگذاری.
4. در SETTINGS باید بنویسد `permanent (Upstash)`؛ اگر نوشت `TEMPORARY` متغیرهای Upstash تنظیم نشده‌اند.

## اجرا روی VPS (۲۴ ساعته)
1. VPS اروپایی (Ubuntu 24.04، حداقل 2GB رم). سرور آمریکا نگیر چون Binance بلاکش می‌کند.
2. دامنه یا ساب‌دامنهٔ duckdns را به IP سرور وصل کن، و `curl -fsSL https://get.docker.com | sh`.
3. پوشه را آپلود کن و: `cp .env.example .env` (DOMAIN و APP_PASSWORD را عوض کن) سپس `docker compose up -d --build`.
4. لاگ: `docker compose logs -f app` — داده‌ی پایدار در پوشهٔ `data/` می‌ماند.

## تست محلی
`pip install -r requirements.txt` و `python app.py` و باز کردن `http://localhost:8000`
