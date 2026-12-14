# syntax=docker/dockerfile:1.7

# ==============================================================================
# Stage 1: Dependency Installer (Production deps only, BuildKit npm cache)
# ==============================================================================
FROM node:20.18.0-bookworm-slim AS deps

WORKDIR /app

# Copy only package manifests first to preserve layer cache across source edits
COPY app/package*.json ./

# Use deterministic `npm ci` when package-lock.json is present; fallback to `npm install`
# for first-time local runs before lockfile generation. Cache mount keeps /root/.npm
# outside the committed image layer.
RUN --mount=type=cache,target=/root/.npm \
    if [ -f package-lock.json ]; then \
      npm ci --omit=dev; \
    else \
      npm install --omit=dev --no-audit --no-fund; \
    fi && \
    npm cache clean --force

# ==============================================================================
# Stage 2: Minimal Production Runtime (Non-root user, HEALTHCHECK, Exec CMD)
# ==============================================================================
FROM node:20.18.0-bookworm-slim AS runner

ARG APP_VERSION=1.0.0
ENV NODE_ENV=production \
    HOST=0.0.0.0 \
    PORT=3000 \
    APP_VERSION=${APP_VERSION}

WORKDIR /app

# Copy production dependencies and application source owned by non-root `node` (UID 1000)
COPY --from=deps --chown=node:node /app/node_modules ./node_modules
COPY --chown=node:node app/package.json ./package.json
COPY --chown=node:node app/server.js ./server.js

# Drop root privileges
USER node

EXPOSE 3000

# Container-level liveness check using built-in Node fetch (no curl required!)
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD ["node", "-e", "fetch('http://127.0.0.1:3000/health').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"]

# Exec-form CMD launches Node directly as PID 1 for instant SIGTERM connection draining
CMD ["node", "server.js"]
