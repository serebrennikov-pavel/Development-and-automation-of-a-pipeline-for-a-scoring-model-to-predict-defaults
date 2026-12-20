# syntax=docker/dockerfile:1.7
# Многостадийная сборка frontend: сборка статики Node и раздача через nginx non-root.

FROM node:22-alpine AS builder
WORKDIR /src
COPY deployment/docker/frontend ./frontend
COPY deployment/docker/frontend/build.mjs ./build.mjs
RUN node build.mjs

FROM nginxinc/nginx-unprivileged:1.31-alpine AS runtime
USER root
RUN apk update && apk upgrade --no-cache && rm -rf /var/cache/apk/*
USER 101
COPY --from=builder /src/dist /usr/share/nginx/html
COPY deployment/docker/nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD wget -qO- http://127.0.0.1:8080/healthz || exit 1
CMD ["nginx", "-g", "daemon off;"]
