# Pure-Rust multi-stage build for Agent Trace Collector (`atc` binary).
# Uses rustls + ring + bundled SQLite — zero OpenSSL or Python runtime deps.
FROM rust:bookworm AS builder

WORKDIR /build

# Copy workspace manifests & crates (rust/target is excluded via .dockerignore)
COPY rust/Cargo.toml rust/Cargo.lock /build/rust/
COPY rust/crates /build/rust/crates

WORKDIR /build/rust
RUN cargo build --release --locked -p atc-cli

FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /build/rust/target/release/atc /usr/local/bin/atc
COPY src/dashboard.html src/changelog.json src/favicon.svg src/favicon.ico src/apple-touch-icon.png /app/src/

ENV APP_DIR=/app/src \
    PORT=8430 \
    EXPORTS_DIR=/app/exports \
    CERTS_DIR=/app/certs \
    MALLOC_ARENA_MAX=2 \
    RUST_LOG=info

RUN mkdir -p /app/exports /app/certs

EXPOSE 8430

CMD ["atc", "web"]
