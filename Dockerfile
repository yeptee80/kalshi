FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV KALSHI_DB_PATH=/app/data/kalshi.db

COPY . .

RUN python -m pip install --no-cache-dir .

CMD ["python", "-m", "kalshi_bot.execution.engine", "--mode", "paper", "--interval", "60"]
