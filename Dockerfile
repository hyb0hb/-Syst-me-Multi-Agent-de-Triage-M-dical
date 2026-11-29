# ==============================================================================
# MedTriage AI — Image Docker (FastAPI + MobileNetV2 + Random Forest + Logit)
# ==============================================================================

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MEDTRIAGE_HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

# Installation des dépendances Python (couche mise en cache)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copie du code source, des modèles sérialisés et de l'interface Web
COPY . /app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5)" || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
