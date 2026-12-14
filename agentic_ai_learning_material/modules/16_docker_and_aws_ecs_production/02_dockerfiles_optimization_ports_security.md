# Part 2: Dockerfiles, Image Optimization, Port Mapping, Registries & Security (Topics 10–16)

> **Chapter Scope:** Writing production-grade Dockerfiles for Node.js, mastering PID 1 `SIGTERM` signal forwarding, maximizing build layer cache hits, choosing between Alpine (`musl`), Debian `slim`, and Distroless, avoiding the `127.0.0.1` container port-mapping trap, publishing immutable `@sha256:` OCI artifacts, shrinking ~1 GB Node images down to ~120 MB via Multi-Stage builds, and locking down containers with non-root users, `--read-only`, `--cap-drop=ALL`, BuildKit secrets, and CVE scanning.

---

## Table of Contents

10. [Creating and Using a Dockerfile to Containerize Node.js Apps](#10-creating-and-using-a-dockerfile-to-containerize-nodejs-apps)
11. [Best Practices to Optimize Docker Images for Speed and Performance](#11-best-practices-to-optimize-docker-images-for-speed-and-performance)
12. [Understanding and Implementing Port Mapping in Docker Containers](#12-understanding-and-implementing-port-mapping-in-docker-containers)
13. [Auto Port Mapping in Docker: Dynamic Exposure of Container Ports](#13-auto-port-mapping-in-docker-dynamic-exposure-of-container-ports)
14. [Publishing Docker Images to Docker Hub or Private Registries](#14-publishing-docker-images-to-docker-hub-or-private-registries)
15. [Building Optimized Multi-Stage Docker Images for Production Use](#15-building-optimized-multi-stage-docker-images-for-production-use)
16. [Security Best Practices for Running Docker Containers Safely](#16-security-best-practices-for-running-docker-containers-safely)

---

## 10. Creating and Using a Dockerfile to Containerize Node.js Apps

### Beginner Intuition

A **`Dockerfile`** is an automated recipe card for building a Docker image. Instead of SSH-ing into a server and typing `apt install`, `mkdir`, and `npm install` by hand, you write those exact steps in a plain text file so Docker can replay them identically every time.

Let's look at a clean starter `Dockerfile` for a Node.js Express app:

```dockerfile
# 1. Start from an official Node.js base image
FROM node:20.18.0-bookworm-slim

# 2. Set working directory inside the image (creates it if missing)
WORKDIR /app

# 3. Copy dependency manifests and install packages
COPY package.json package-lock.json ./
RUN npm ci --omit=dev

# 4. Copy application source code
COPY . .

# 5. Runtime environment configuration & port documentation
ENV NODE_ENV=production
ENV PORT=3000
EXPOSE 3000

# 6. Exec-form command to launch the server directly as PID 1
CMD ["node", "server.js"]
```

Build and run it:
```bash
docker build -t my-node-app:1.0.0 .
docker run -d --name node-demo -p 3000:3000 my-node-app:1.0.0
```

### Intermediate Mechanics: Core Instructions & `CMD` vs. `ENTRYPOINT`

| Instruction | Build-Time vs Run-Time | Purpose & Key Gotchas |
| :--- | :--- | :--- |
| `FROM` | Build-time | Sets base rootfs layer. Always pin `major.minor.patch` (never bare `node:latest`). |
| `WORKDIR` | Build + Runtime default | Sets `cd` for subsequent `RUN`, `COPY`, `CMD`, and `docker exec`. Prefer absolute paths (`/app`). |
| `COPY` vs `ADD` | Build-time | **Always prefer `COPY`**. `ADD` silently unpacks local tarballs and fetches remote URLs (supply-chain risk). |
| `RUN` | Build-time | Executes a command inside a temporary build container and commits the filesystem diff as a new layer. |
| `ENV` | Build + Runtime | Persists into the final container environment. Never put API keys/passwords in `ENV`! |
| `EXPOSE` | Metadata only | Documents which port the app listens on. Does **NOT** publish the port to the host (use `-p` or `-P`). |
| `ENTRYPOINT` | Runtime | Fixed executable prefix (`["node"]`). Harder to override accidentally. |
| `CMD` | Runtime | Default arguments (`["server.js"]`), or full command if no `ENTRYPOINT`. Easily overridden via `docker run <image> sh`. |

How `ENTRYPOINT` and `CMD` combine:
```dockerfile
ENTRYPOINT ["node"]
CMD ["server.js"]
# Default run executes: node server.js
# `docker run my-image scripts/migrate.js` executes: node scripts/migrate.js
```

### Very Advanced / Production Internals: Exec-Form vs. Shell-Form & PID 1 `SIGTERM` Forwarding

This is one of the highest-impact production concepts in container engineering:

- **Shell Form:** `CMD node server.js` (no JSON brackets)
  Docker wraps your command in `/bin/sh -c "node server.js"`. Now **`/bin/sh` is PID 1**, and `node` is PID 7 (a child process).
- **Exec Form:** `CMD ["node", "server.js"]` (JSON array)
  Docker calls `execve()` directly. **`node` is PID 1**.

#### Why PID 1 Matters During `docker stop` and AWS ECS Rolling Deploys
In Linux, **PID 1 is special**: the kernel blocks default signal handlers (including `SIGTERM`) unless PID 1 explicitly installs a handler. `/bin/sh` (dash/ash) **does NOT forward `SIGTERM` to child processes**!

```mermaid
sequenceDiagram
    participant ECS as "ECS Agent / docker stop"
    participant SH as "PID 1: /bin/sh -c (Shell Form)"
    participant Node as "PID 7: node server.js"

    ECS->>SH: "Send SIGTERM (please drain HTTP connections)"
    Note over SH: "/bin/sh ignores or fails to forward SIGTERM!"
    Note over Node: "Node NEVER knows shutdown started; drops live requests!"
    ECS->>SH: "Timeout (10s/30s) expires -> Send SIGKILL (Exit 137)"
```

Contrast that with **Exec Form (`CMD ["node", "server.js"]`)**:
1. ECS / `docker stop` sends `SIGTERM` directly to **PID 1 (`node`)**.
2. Your Node.js `process.on('SIGTERM', ...)` handler immediately stops accepting new connections (`server.close()`), finishes in-flight requests, closes DB pools, and exits with code **`0`** in <1 second—zero dropped customer requests!

> [!WARNING]
> **Watch Out for `npm start` as `CMD`!** Even in exec form (`CMD ["npm", "start"]`), `npm` spawns `sh -c "node server.js"` and frequently swallows or delays `SIGTERM` forwarding while returning exit code `143` or `1`. **Always invoke `["node", "server.js"]` directly in production.** If you *must* wrap a shell script, use `exec node server.js` as the final line so the shell replaces itself with `node` as PID 1, or pass `--init` (`tini`).

---

## 11. Best Practices to Optimize Docker Images for Speed and Performance

### Beginner Intuition

Imagine baking a 10-layer wedding cake where every time you change the cherry on top (your `server.js` code), you throw away the whole cake and re-bake all 10 layers from scratch—including spending 45 seconds downloading `node_modules` from the internet!

Docker uses a **layer cache**. If an instruction and its input files have not changed since the last build, Docker reuses the cached layer in milliseconds. The secret to fast builds is **ordering instructions from least-frequently changed to most-frequently changed**.

### Intermediate Mechanics: Cache Ordering, `.dockerignore`, and `npm ci`

#### Bad Cache Order (Slow: Re-runs `npm install` on every code edit!)
```dockerfile
COPY . .                 # Changes whenever ANY .js file changes -> busts cache!
RUN npm install          # Re-downloads 500 packages every single build!
```

#### Good Cache Order (Fast: `npm ci` stays cached!)
```dockerfile
WORKDIR /app

# Step 1: Copy ONLY lockfiles first
COPY package.json package-lock.json ./

# Step 2: Deterministic production install (cached unless lockfile changes!)
RUN npm ci --omit=dev && npm cache clean --force

# Step 3: Copy application source LAST
COPY src/ ./src/
```

#### Essential `.dockerignore` File
Without `.dockerignore`, `docker build .` sends your local `node_modules/` (hundreds of MBs), `.git/` history, `.env` secrets, and OS files into the Docker build context daemon *before* building even begins—and `COPY . .` may overwrite container-compiled `node_modules` with macOS binaries!

```gitignore
# .dockerignore
node_modules
npm-debug.log*
.git
.gitignore
.env
.env.*
dist
coverage
.DS_Store
README.md
```

### Very Advanced / Production Internals: Alpine (`musl`) vs. Debian `slim` (`glibc`) vs. Distroless

Choosing the right base image balances **image size**, **C-library ABI compatibility**, **DNS behavior**, and **CVE attack surface**:

| Base Image | Typical Size (Node 20) | C Standard Library | Package Manager & Shell | Production Pros & Hidden Traps |
| :--- | :--- | :--- | :--- | :--- |
| `node:20-bookworm` (Full) | ~1.1 GB | `glibc` | `apt`, `bash`, `git`, `python3`, `gcc` | Huge attack surface (hundreds of CVEs). Only use as a `builder` stage if compiling native addons. |
| `node:20-bookworm-slim` | ~210 MB | `glibc` | Minimal `apt`, `sh`/`bash` | **Best general default.** Full `glibc` compatibility for prebuilt native binaries (`sharp`, `onnxruntime`, `prisma`, `sqlite3`). |
| `node:20-alpine` | ~135 MB | **`musl libc`** | `apk`, `sh` | Tiny, fast pulls. **Traps:** (1) Native binaries expecting `glibc` fail or recompile slowly; (2) `musl` DNS resolver lacks TCP fallback/search-domain quirks in older versions; (3) `musl` malloc contention under heavy multithreading (`sharp`/`libvips`). |
| `gcr.io/distroless/nodejs20-debian12` | ~125 MB | `glibc` | **NONE** (no `apt`, no `sh`, no `curl`) | **Gold standard for security.** Minimal CVEs; attacker achieving RCE cannot even spawn `/bin/sh`. |

```mermaid
flowchart TD
    Q1{"Need native C++ binaries or glibc wheels?"}
    Q1 -->|"Yes (Prisma, Sharp, AI/ML libs)"| Q2{"Need shell inside container for ops?"}
    Q1 -->|"No (Pure JS/TS)"| Alpine["node:20-alpine or Distroless"]
    Q2 -->|"Yes"| Slim["node:20-bookworm-slim (Recommended Default)"]
    Q2 -->|"No (Max Security)"| Distro["gcr.io/distroless/nodejs20-debian12"]
```

> [!TIP]
> **Why `npm ci --omit=dev` Over `npm install`?** `npm ci` deletes any pre-existing `node_modules`, installs **exact** versions from `package-lock.json` without mutating it, fails loudly if `package.json` and `package-lock.json` are out of sync, and skips `devDependencies` (TypeScript, Jest, ESLint) via `--omit=dev`.

---

## 12. Understanding and Implementing Port Mapping in Docker Containers

### Beginner Intuition

Every container lives inside its own private network bubble with its own private IP address (e.g., `172.17.0.2`) and its own port range (`0–65535`). Even if your Node.js app inside the container says `Listening on port 3000`, your browser on your laptop (`http://localhost:3000`) **cannot reach it** unless you explicitly punch a doorway from a host port into the container port using `-p`.

Syntax: `-p <HOST_PORT>:<CONTAINER_PORT>`
```bash
# Map laptop port 8080 -> container port 3000
docker run -d -p 8080:3000 --name api my-node-app:1.0.0

# Bind ONLY to host loopback (recommended for local DBs so Wi-Fi neighbors can't hit it!)
docker run -d -p 127.0.0.1:5432:5432 --name pg postgres:16-alpine

# Map UDP port (e.g., DNS or game server)
docker run -d -p 5353:5353/udp my-dns
```

### Intermediate Mechanics: The `0.0.0.0` vs. `127.0.0.1` Inside-Container Trap!

This is **the #1 reason developers say "Docker port mapping isn't working"** (and a top cause of AWS ECS ALB health check failures):

```mermaid
flowchart LR
    Host["Host Client: curl localhost:8080"] -->|"DNAT 8080 -> 172.17.0.2:3000"| Eth0["Container eth0 (172.17.0.2)"]
    Eth0 -->|"WORKS: App bound to 0.0.0.0:3000"| AppOK["Node Server Listening on 0.0.0.0:3000"]
    Eth0 -.->|"CONNECTION RESET / REFUSED!"| AppBad["App bound to 127.0.0.1:3000 (Loopback Only!)"]
    Loop["Container lo (127.0.0.1)"] --- AppBad
```

Inside a container, **`127.0.0.1` (`localhost`) is the container's OWN private loopback interface**, isolated from `eth0`!
- If your server binds to `127.0.0.1:3000` (common default in Vite, Flask dev server, FastAPI `uvicorn` default, Next.js dev), traffic arriving via Docker `-p 8080:3000` or an AWS ALB arrives on **`eth0` (`172.17.0.2` / VPC ENI IP)** and is immediately rejected with `Connection refused` / `Empty reply from server`.
- **Always bind servers inside containers to `0.0.0.0`** (all interfaces):
  ```javascript
  // CORRECT inside containers:
  app.listen(3000, '0.0.0.0', () => console.log('Listening on 0.0.0.0:3000'));
  ```

### Very Advanced / Production Internals: How Docker Implements `-p` (`iptables` DNAT + `docker-proxy`)

When you run `docker run -p 8080:3000`, Docker performs two things on the Linux host:
1. **Kernel `netfilter` / `iptables` DNAT rule** in the `DOCKER` chain:
   ```text
   Chain DOCKER (2 references)
   target     prot opt source      destination
   DNAT       tcp  --  0.0.0.0/0   0.0.0.0/0   tcp dpt:8080 to:172.17.0.2:3000
   ```
   Incoming packets on external interfaces are translated at wire speed inside the kernel without leaving kernel space.
2. **Userland `docker-proxy` process** (if `userland-proxy: true`, the default): listens on host `:8080` as a fallback for older kernels where hairpin NAT from host `localhost` to bridge `docker0` failed. Notice that binding `-p 8080:3000` exposes port `8080` on **`0.0.0.0` of the host**—which on Ubuntu/Linux **bypasses UFW host firewall rules** because Docker inserts rules directly into the `PREROUTING`/`DOCKER` chains! Always bind sensitive local ports to `127.0.0.1:5432:5432`.

---

## 13. Auto Port Mapping in Docker: Dynamic Exposure of Container Ports

### Beginner Intuition

What if you want to spin up **5 copies** of the same web server on one machine? You cannot bind all 5 to host port `3000`—port `3000` can only belong to one process at a time.

With **`-P` (uppercase P, `--publish-all`)**, Docker reads the `EXPOSE` ports declared inside the image's `Dockerfile` and automatically picks free high-numbered ports on the host (e.g., `32768`, `32769`, `32770`) for you!

### Intermediate Mechanics: `EXPOSE` + `-P` + `docker port`

```bash
# Image Dockerfile contains: EXPOSE 3000 9090
docker run -d -P --name web-1 my-node-app:1.0.0
docker run -d -P --name web-2 my-node-app:1.0.0

# Discover which host ports Docker assigned
docker port web-1
# Output:
# 3000/tcp -> 0.0.0.0:55001
# 3000/tcp -> [::]:55001

# Programmatic lookup of just the mapped host port for 3000/tcp
HOST_PORT=$(docker port web-1 3000/tcp | head -n1 | cut -d: -f2)
curl "http://localhost:${HOST_PORT}/health"
```

### Very Advanced / Production Internals: Ephemeral Port Range & CI Integration Testing

1. **Where `-P` Gets Ports:** Docker asks the Linux kernel for an available socket in `/proc/sys/net/ipv4/ip_local_port_range` (typically `32768–60999`).
2. **Where `-P` Fails Silently:** If the `Dockerfile` has **no `EXPOSE` instruction** (and no `--expose` CLI flag), `docker run -P` publishes **zero ports**.
3. **Production Use Case (Testcontainers & Parallel CI):** Tools like **Testcontainers** rely on random/ephemeral host port assignment (`-P` or `-p 0:5432`) so 16 parallel CI test suites can each spin up their own PostgreSQL container on the same build runner without port collisions, then query `docker port` (via Docker API) to build the dynamic `DATABASE_URL`.

---

## 14. Publishing Docker Images to Docker Hub or Private Registries

### Beginner Intuition

Just like you push source code to GitHub so teammates and servers can `git pull` it, you push built Docker images to a **Container Registry** (Docker Hub, GitHub Container Registry `ghcr.io`, or AWS ECR).

An image reference has up to four parts:
```text
ghcr.io       / acme-org   / orders-api : 1.4.2
[Registry]      [Namespace]  [Repo]       [Tag]
```
*(If you omit the registry, Docker assumes `docker.io`, i.e. Docker Hub. If you omit the tag, Docker assumes `:latest`.)*

### Intermediate Mechanics: Login, Tagging, and Pushing

```bash
# 1. Authenticate (prefer stdin over -p password so secrets stay out of shell history!)
echo "$DOCKER_PAT" | docker login ghcr.io -u your-username --password-stdin

# 2. Tag local image with SemVer + Git SHA (never rely solely on :latest!)
GIT_SHA=$(git rev-parse --short HEAD)
docker tag my-node-app:1.0.0 ghcr.io/acme-org/orders-api:1.4.2
docker tag my-node-app:1.0.0 ghcr.io/acme-org/orders-api:${GIT_SHA}

# 3. Push both tags (shared layers are uploaded ONCE and deduplicated!)
docker push ghcr.io/acme-org/orders-api:1.4.2
docker push ghcr.io/acme-org/orders-api:${GIT_SHA}
```

#### Why `:latest` Is Dangerous in Production
`:latest` does **not** magically mean "newest version"—it is just a plain mutable string tag. If ECS rolls back or scales out a new task tomorrow after someone overwrote `:latest`, two tasks in the same service can run **different code** under the exact same tag! Always deploy **Git SHA tags (`sha-a1b2c3d`)**, **SemVer (`1.4.2`)**, or **immutable `@sha256:` digests**.

### Very Advanced / Production Internals: OCI Manifests, Multi-Arch Index, and Content-Addressable Digests

When `docker push` executes, the registry does not store one giant blob—it stores a structured hierarchy:

```mermaid
flowchart TB
    Index["OCI Image Index / Manifest List (sha256:aaa111...)"]
    Index -->|"linux/amd64"| M_AMD["AMD64 Manifest (sha256:bbb222...)"]
    Index -->|"linux/arm64"| M_ARM["ARM64 Manifest (sha256:ccc333...)"]
    M_AMD --> C_AMD["Config Blob (sha256:...)"]
    M_AMD --> L_AMD["Layer Blobs (gzip/zstd tarballs)"]
    M_ARM --> C_ARM["Config Blob (sha256:...)"]
    M_ARM --> L_ARM["Layer Blobs (gzip/zstd tarballs)"]
```

1. **Deduplication Across Pushes:** Before uploading a layer, the Docker client issues `HEAD /v2/<repo>/blobs/sha256:<hash>`. If the registry already holds that layer (even from another team's repo or an earlier build), upload is **skipped in 0 ms**.
2. **Immutable Digest Pinning:**
   ```bash
   # Inspect the exact immutable digest produced by push
   docker inspect --format='{{index .RepoDigests 0}}' ghcr.io/acme-org/orders-api:1.4.2
   # -> ghcr.io/acme-org/orders-api@sha256:8f4e2a...
   ```
   Even if an attacker compromises a tag and force-pushes over `:1.4.2`, pinning `@sha256:8f4e2a...` guarantees cryptographic integrity.

---

## 15. Building Optimized Multi-Stage Docker Images for Production Use

### Beginner Intuition

Building a modern TypeScript/Node.js app requires heavy tools: the TypeScript compiler (`tsc`), `devDependencies`, C++ compilers (`build-essential`, `python3`), and test suites. Once compiled into `dist/server.js`, **none of those build tools are needed to run the app**.

A **Multi-Stage Dockerfile** uses multiple `FROM` statements in one file:
1. **Stage 1 (`deps`):** Installs production `node_modules`.
2. **Stage 2 (`builder`):** Installs all `devDependencies`, compiles TypeScript (`npm run build`), runs unit checks.
3. **Stage 3 (`runner`):** Starts from a clean minimal `slim`/`alpine`/`distroless` image and copies **only** production `node_modules` and compiled `dist/`—leaving compilers, `.ts` sources, and `devDependencies` behind!

### Intermediate Mechanics: Real Size Drop (~1,050 MB -> ~125 MB)

```dockerfile
# syntax=docker/dockerfile:1.7

# ==============================================================================
# Stage 1: Production Dependencies Only
# ==============================================================================
FROM node:20.18.0-bookworm-slim AS deps
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev && npm cache clean --force

# ==============================================================================
# Stage 2: Build / Compile Stage (DevDeps + TypeScript / Bundler)
# ==============================================================================
FROM node:20.18.0-bookworm AS builder
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY tsconfig.json ./
COPY src/ ./src/
RUN npm run build

# ==============================================================================
# Stage 3: Minimal Production Runtime
# ==============================================================================
FROM node:20.18.0-alpine3.20 AS runner
WORKDIR /app

ENV NODE_ENV=production
ENV PORT=3000

# Create/use unprivileged user (node image ships UID/GID 1000 'node')
COPY --from=deps --chown=node:node /app/node_modules ./node_modules
COPY --from=builder --chown=node:node /app/dist ./dist
COPY --chown=node:node package.json ./

USER node
EXPOSE 3000
CMD ["node", "dist/server.js"]
```

```mermaid
flowchart LR
    S1["Stage 1: deps (bookworm-slim + prod node_modules)"] -->|"COPY --from=deps /app/node_modules"| S3["Stage 3: runner (alpine ~125 MB)"]
    S2["Stage 2: builder (full bookworm ~1.1 GB + tsc + devDeps)"] -->|"COPY --from=builder /app/dist"| S3
    Trash["Discarded: gcc, python3, devDeps, src/*.ts, npm cache (~950 MB saved!)"] -.-> S2
```

### Very Advanced / Production Internals: BuildKit Parallel Stage Execution & ABI Consistency Caution

1. **Parallel DAG Execution:** BuildKit parses the dependency graph across stages. Because `deps` and `builder` do not depend on each other, BuildKit executes Stage 1 and Stage 2 **concurrently**!
2. **Targeting Specific Stages (`--target`):**
   ```bash
   # Run tests inside the builder stage in CI without producing a separate Dockerfile
   docker build --target builder -t my-app:ci-test .
   docker run --rm my-app:ci-test npm test
   ```
3. **Critical Native-Addon ABI Warning:** Notice in the example above `deps` used `bookworm-slim` (`glibc`) while `runner` used `alpine` (`musl`). For pure JS dependencies, that works fine. **If you have native C++ bindings (`bcrypt`, `sharp`, `sqlite3`)**, `deps` and `runner` **MUST share the same OS/libc family** (e.g., both `bookworm-slim`, or both `alpine3.20`) so compiled `.node` binaries link properly at runtime!

---

## 16. Security Best Practices for Running Docker Containers Safely

### Beginner Intuition

By default, processes inside a Docker container run as **`root` (UID 0)**, have a writable filesystem, and retain several Linux privileges ("capabilities"). If an attacker finds a bug in your Node.js app (like path traversal or command injection), running as `root` inside a writable container gives them far more power to tamper with binaries, download malware, or attempt a kernel exploit.

Securing a container follows **Least Privilege**: give the container *only* the exact user ID, disk write access, and kernel capabilities it genuinely needs—nothing more.

### Intermediate Mechanics: Five Concrete Hardening Controls

#### 1. Non-Root `USER` Inside Dockerfile
```dockerfile
# For Debian/Ubuntu/Alpine Node images, UID 1000 ('node') already exists.
# On custom images, create a dedicated system user:
RUN addgroup -S appgroup && adduser -S appuser -G appgroup
COPY --chown=appuser:appgroup dist/ ./dist/
USER appuser
```
*(Verify at runtime: `docker exec <id> id` should print `uid=1000(node)`—never `uid=0(root)`!)*

#### 2. Read-Only Root Filesystem + Dropped Capabilities at Runtime
```bash
docker run -d \
  --name hardened-api \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  -p 3000:3000 \
  my-node-app:1.0.0
```
- **`--read-only`:** Prevents attackers (or buggy apps) from modifying binaries or dropping payloads anywhere on `/`. Mount a size-capped `--tmpfs /tmp` if libraries need scratch space, with `noexec` so dropped binaries cannot execute.
- **`--cap-drop=ALL`:** Strips all Linux capabilities (even `NET_RAW` used for packet sniffing/ARP spoofing). Add back only what's required (e.g., `--cap-add=NET_BIND_SERVICE` only if binding port `< 1024`).
- **`--security-opt=no-new-privileges:true`:** Blocks privilege escalation via `setuid`/`setgid` binaries.

#### 3. Never Bake Secrets Into `ENV`, `ARG`, or Layers!
**Anti-pattern (DANGER!):**
```dockerfile
ARG NPM_TOKEN
ENV DATABASE_URL=postgres://admin:SuperSecret123@db:5432/prod  # <-- VISIBLE FOREVER in `docker history` & `docker inspect`!
COPY .npmrc /root/.npmrc
RUN npm ci
RUN rm /root/.npmrc   # <-- STILL IN LAYER HISTORY! Anyone can extract it from layer N-1!
```

### Very Advanced / Production Internals: BuildKit `--mount=type=secret` & CVE Scanning

#### Secret Injection During Build Without Leaving Traces
BuildKit mounts a secret into memory (`tmpfs`) for the duration of a single `RUN` instruction—it is **never committed to any OCI layer or image metadata**:

```dockerfile
# syntax=docker/dockerfile:1.7
FROM node:20.18.0-bookworm-slim
WORKDIR /app
COPY package.json package-lock.json ./

# Secret exists ONLY during this single RUN command inside /run/secrets/npmrc
RUN --mount=type=secret,id=npmrc,target=/root/.npmrc \
    npm ci --omit=dev
```

Build with:
```bash
DOCKER_BUILDKIT=1 docker build --secret id=npmrc,src=$HOME/.npmrc -t private-api:1.0.0 .
```
Check `docker history private-api:1.0.0`—zero trace of your npm token! (For **runtime** secrets, inject via AWS Secrets Manager in ECS Task Definitions or runtime `env_file`/mounted tmpfs—never `Dockerfile` `ENV`.)

#### Continuous Vulnerability (CVE) Scanning with Trivy & Docker Scout
Always gate CI/CD pipelines on CRITICAL/HIGH OS & npm vulnerabilities:
```bash
# Scan local image with Aqua Trivy (fail CI if CRITICAL/HIGH fixable CVEs exist)
trivy image --severity HIGH,CRITICAL --ignore-unfixed --exit-code 1 my-node-app:1.0.0

# Or using Docker Scout
docker scout cves my-node-app:1.0.0 --only-severity critical,high
```

> [!CAUTION]
> **Never Mount `/var/run/docker.sock` Inside Application Containers in Production.** Giving a web app or CI container access to the host's Docker socket grants unrestricted root control over the entire host machine. If you need to build images inside CI, use rootless BuildKit (`moby/buildkit:rootless`) or Kaniko instead of Docker-out-of-Docker socket mounts.
