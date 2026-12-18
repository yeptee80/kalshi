FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN python -m pip install --no-cache-dir cryptography==46.0.3
COPY secure_export.py /app/secure_export.py
# No bot code or trading entry point is included. Never restart automatically.
CMD ["python", "-c", "import time; time.sleep(600)"]
