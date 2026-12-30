# One image: the built web app served by the FastAPI process (single origin).
#   docker compose up --build     (see docker-compose.yml)

FROM node:22-slim AS web
WORKDIR /web
COPY front/package.json front/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY front/ ./
RUN npm run build

FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 FRONTEND_DIST_DIR=/app/front/dist
WORKDIR /app/back
COPY back/requirements.txt back/requirements-postgres.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-postgres.txt
COPY back/ ./
COPY --from=web /web/dist /app/front/dist
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
