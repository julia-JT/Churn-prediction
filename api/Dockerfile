# === Этап 1: сборка зависимостей ===
FROM python:3.11-slim AS builder

WORKDIR /app

# Создаём пользователя с домашней директорией
RUN addgroup --system app && adduser --system --home /home/app --shell /bin/bash app

# Устанавливаем зависимости от имени app
USER app
ENV HOME=/home/app
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# === Этап 2: production-образ ===
FROM python:3.11-slim

# Устанавливаем системные зависимости для LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Создаём того же пользователя
RUN addgroup --system app && adduser --system --home /home/app --shell /bin/bash app

# Создаём /app от root и передаём владение
RUN mkdir -p /app
RUN chown app:app /app

USER app
WORKDIR /app
ENV HOME=/home/app

# Копируем зависимости из builder
COPY --from=builder --chown=app:app /home/app/.local /home/app/.local
ENV PATH=/home/app/.local/bin:$PATH

# Копируем код API
COPY --chown=app:app api/ ./

# Создаём папку для моделей
RUN mkdir -p models

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
