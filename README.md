# Pooya Crypto Lab — نسخهٔ وب (صفحهٔ اول: PREDICT)

## اجرا روی سرور (۲۴ ساعته)
1. یک VPS اروپایی ارزان بگیر (Ubuntu 24.04، حداقل 2GB رم). سرورهای آمریکا را نگیر چون Binance آنها را بلاک می‌کند.
2. یک دامنه بگیر یا ساب‌دامنهٔ رایگان از duckdns.org بساز و آن را به IP سرور وصل کن.
3. روی سرور: `curl -fsSL https://get.docker.com | sh`
4. پوشهٔ پروژه را آپلود کن (scp یا FileZilla) و داخلش:
   ```
   cp .env.example .env     # DOMAIN و APP_PASSWORD را در .env عوض کن
   docker compose up -d --build
   ```
5. در مرورگر برو به `https://دامنه-تو`. نام کاربری دلخواه است، رمز همان APP_PASSWORD.

## دستورهای مفید
- لاگ: `docker compose logs -f app`
- آپدیت بعد از تغییر کد: `docker compose up -d --build`
- دادهٔ پایدار (history، cache) در پوشهٔ `data/` می‌ماند.

## تست روی کامپیوتر/Pydroid
`pip install -r requirements.txt` و بعد `python app.py` و باز کردن `http://localhost:8000`
