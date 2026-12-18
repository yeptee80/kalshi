FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN python -m pip install --no-cache-dir cryptography==46.0.3 PyJWT==2.13.0
COPY secure_export.py export_oidc.py export_server.py /app/
# This image contains no trading engine. Export requires explicit configuration.
CMD ["python", "/app/export_server.py"]
