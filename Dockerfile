# NSA CNSA 2.0 / Post-Quantum TLS ready container (Debian Trixie ships OpenSSL 3.5+ with X25519MLKEM768).
# Run isolated Twin rollouts with:
#   docker run --rm --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=256m \
#     --cap-drop=ALL --security-opt=no-new-privileges habit:latest demo --out-dir /tmp/demo

FROM python:3.12-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN groupadd --gid 10001 habit && \
    useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin habit

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir . && chown -R habit:habit /app

USER 10001:10001
ENTRYPOINT ["habit"]
CMD ["--help"]
