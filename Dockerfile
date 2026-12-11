FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV LAB_DATA=/app/lab_data PYTHONUNBUFFERED=1
# ONE worker on purpose: models, data and the future PAPER account live in this process's memory
CMD ["gunicorn","-w","1","--threads","8","--timeout","300","-b","0.0.0.0:8000","app:app"]
