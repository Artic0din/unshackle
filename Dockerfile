# syntax=docker/dockerfile:1
# Runs `unshackle serve` as a non-root user. See docs/guide/docker.md.

ARG PYTHON_IMAGE=python:3.12-slim-bookworm

FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
# git fetches the git-pinned dependencies in uv.lock
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md LICENSE ./
COPY unshackle ./unshackle
# --no-editable puts unshackle itself in the venv, so the runtime image needs only /opt/venv
RUN uv sync --locked --no-dev --no-editable

FROM ${PYTHON_IMAGE}
# git clones the service repos listed under directories.services, over SSH with openssh-client;
# libmediainfo backs pymediainfo
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates ffmpeg git libmediainfo0v5 mkvtoolnix openssh-client tzdata \
    && rm -rf /var/lib/apt/lists/*
ARG UID=1000
ARG GID=1000
RUN groupadd --gid "${GID}" unshackle \
    && useradd --uid "${UID}" --gid "${GID}" --home-dir /data --no-create-home --shell /usr/sbin/nologin unshackle \
    && mkdir -p /config/unshackle /data /downloads \
    && chown -R "${UID}:${GID}" /config /data /downloads
COPY --from=builder /opt/venv /opt/venv
# unshackle reads $XDG_CONFIG_HOME/unshackle/unshackle.yaml and finds extra tools in $XDG_DATA_HOME/unshackle/binaries
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HOME=/data \
    XDG_CONFIG_HOME=/config \
    XDG_DATA_HOME=/data \
    XDG_CACHE_HOME=/data/.cache
WORKDIR /data
USER ${UID}:${GID}
EXPOSE 8786
STOPSIGNAL SIGTERM
ENTRYPOINT ["unshackle"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8786"]
