# Routy gateway image: Python 3.12 slim, non-root, migrations applied at startup.
FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels ".[postgres]"

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ROUTY_HOME=/app \
    ROUTY_CONFIG=/app/configs/routy.yaml \
    DATABASE_URL=sqlite:////app/data/routy.db \
    ROUTY_LOG_FORMAT=json
RUN groupadd --system routy && useradd --system --gid routy --home-dir /app --shell /usr/sbin/nologin routy
WORKDIR /app
COPY --from=build /wheels /wheels
RUN pip install /wheels/*.whl && rm -rf /wheels
COPY alembic.ini ./
COPY migrations ./migrations
COPY configs ./configs
RUN mkdir -p /app/data && chown -R routy:routy /app/data
USER routy
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"
CMD ["routy", "serve", "--host", "0.0.0.0", "--port", "8000"]
