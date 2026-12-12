FROM python:3.12-slim-bookworm AS build
WORKDIR /src
COPY pyproject.toml ./
COPY .agents/plugins/marketplace.json .agents/plugins/
COPY .claude-plugin/marketplace.json .claude-plugin/
COPY plugins/chemspace-copilot/ plugins/chemspace-copilot/
COPY skills/ skills/
COPY src/cs_copilot/ src/cs_copilot/
COPY workflow_catalog/ workflow_catalog/
COPY packaging/explorer/ packaging/explorer/
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=secret,id=pip_ca,target=/etc/ssl/certs/ca-certificates.crt \
    PIP_CERT=/etc/ssl/certs/ca-certificates.crt python -m pip wheel \
        --only-binary=:all: --wheel-dir=/wheels ./packaging/explorer
WORKDIR /tmp
RUN python -m venv /opt/explorer \
    && /opt/explorer/bin/pip install --no-index --find-links=/wheels /wheels/cs_copilot_explorer-*.whl \
    && /opt/explorer/bin/pip check

FROM python:3.12-slim-bookworm
COPY --from=build /opt/explorer /opt/explorer
ENV PATH="/opt/explorer/bin:${PATH}" \
    CHEMSPACE_WORKSPACE=/work \
    USE_S3=false
RUN useradd --uid 10001 --create-home explorer && install -d -o explorer -g explorer /work
USER explorer
WORKDIR /work
ENTRYPOINT ["chemspace-explorer"]
