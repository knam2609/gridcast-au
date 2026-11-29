# syntax=docker/dockerfile:1
# The GridCast-AU dashboard (docs/plans/m6_plan.md §1, §4 step 3). Build and start it with
# `make dashboard-up`, which starts the API first and passes the commit. Built from the
# repository root; dashboard/Dockerfile.dockerignore lets in only what is copied here.
#
# It installs what the public app installs, dashboard/requirements.txt, and copies nothing of
# the project but the dashboard package, so an import from elsewhere in gridcast fails here
# as it would in the public app.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY dashboard/requirements.txt ./dashboard/
RUN uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-cache -r dashboard/requirements.txt
COPY dashboard/streamlit_app.py ./dashboard/
COPY src/gridcast/__init__.py ./src/gridcast/
COPY src/gridcast/dashboard ./src/gridcast/dashboard
RUN python -m compileall -q src dashboard

RUN useradd --uid 10001 --no-log-init --create-home --home-dir /home/dashboard dashboard
USER dashboard

ARG GIT_SHA=""
ARG GIT_DIRTY=""
LABEL org.opencontainers.image.revision=$GIT_SHA \
      org.gridcast.dirty=$GIT_DIRTY
# No usage statistics from the browser, no file watching, no prompt on first start, and the
# viewer's toolbar (no "Deploy" button or developer options).
ENV PATH=/app/.venv/bin:$PATH \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_CLIENT_TOOLBAR_MODE=viewer

EXPOSE 8501
CMD ["streamlit", "run", "dashboard/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
