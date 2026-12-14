# Part 3: Docker Networking, Volumes, Compose & Custom BuildKit Builds (Topics 17–25)

> **Chapter Scope:** How containers talk to each other and the internet (`docker0`, `veth` pairs, `127.0.0.11` embedded DNS, `host`/`none`/`overlay`/`macvlan`/`ipvlan`), persisting data safely with bind mounts and named volumes (including macOS VirtioFS and UID/GID traps), orchestrating multi-service stacks with Docker Compose (`compose.yaml`, `service_healthy`, multi-tier isolation, `node_modules` volume masking), and supercharging builds with BuildKit `--mount=type=cache` and multi-architecture `buildx`.

---

## Table of Contents

17. [Understanding Docker Bridge Networking for Container Communication](#17-understanding-docker-bridge-networking-for-container-communication)
18. [Creating and Using Custom Docker Bridges for Network Isolation](#18-creating-and-using-custom-docker-bridges-for-network-isolation)
19. [Docker Other Modes of Networking](#19-docker-other-modes-of-networking)
20. [Attaching Host Machine Volumes to Docker Containers for Data Sharing](#20-attaching-host-machine-volumes-to-docker-containers-for-data-sharing)
21. [Creating and Managing Custom Named Volumes in Docker for Persistence](#21-creating-and-managing-custom-named-volumes-in-docker-for-persistence)
22. [Introduction to Docker Compose](#22-introduction-to-docker-compose)
23. [Networking in Docker Compose](#23-networking-in-docker-compose)
24. [Volume in Docker Compose](#24-volume-in-docker-compose)
25. [Custom Docker Builds](#25-custom-docker-builds)

---

## 17. Understanding Docker Bridge Networking for Container Communication

### Beginner Intuition

Think of a Docker **Bridge Network** as a virtual Wi-Fi router / network switch running inside your computer. When you launch two containers without specifying a network, Docker plugs both containers into a default virtual switch called **`bridge`** (backed by a Linux interface named `docker0`, usually on subnet `172.17.0.0/16`).

Both containers get private IPs (e.g., `172.17.0.2` and `172.17.0.3`) and can reach the internet through your laptop's Wi-Fi/Ethernet via NAT (Network Address Translation). **However**, on the *default* `bridge` network, containers cannot find each other by name—`ping redis` fails! They can only reach each other by fragile raw IP address.

### Intermediate Mechanics: Default Bridge Architecture

```mermaid
flowchart TB
    subgraph Host["Linux Host / Docker VM"]
        NIC["Host NIC (eth0: 192.168.1.50)"]
        NAT["iptables MASQUERADE (Outbound NAT)"]
        BR["docker0 Bridge (172.17.0.1/16)"]
        NIC <--> NAT <--> BR
        subgraph C1["Container: api"]
            Eth1["eth0 (172.17.0.2)"]
        end
        subgraph C2["Container: redis"]
            Eth2["eth0 (172.17.0.3)"]
        end
        Eth1 <-->|"veth pair"| BR
        Eth2 <-->|"veth pair"| BR
    end
    Internet["Internet / External APIs"] <--> NIC
```

Verify the default bridge behavior yourself:
```bash
docker run -d --name c1 alpine:3.20 sleep 300
docker run -d --name c2 alpine:3.20 sleep 300

# Inspect c2's IP on default bridge
C2_IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' c2)

# Ping by IP works...
docker exec c1 ping -c 2 "$C2_IP"

# ...but ping by container NAME FAILS on the default bridge!
docker exec c1 ping -c 2 c2
# ping: bad address 'c2'
```

### Very Advanced / Production Internals: `veth` Pairs, `iptables`, and Why Default Bridge Lacks DNS

1. **`veth` (Virtual Ethernet) Pairs:** Whenever a container starts, Docker creates a linked virtual cable (`vethXXXX` <-> `eth0`). One end sits inside the container's `NET` namespace (`eth0`); the other end (`vethXXXX`) stays in the host's root `NET` namespace and is enslaved to the `docker0` Linux bridge.
2. **Outbound SNAT (`MASQUERADE`):** Container packets from `172.17.0.2` destined for `8.8.8.8` traverse `docker0` -> Linux IP forwarding (`net.ipv4.ip_forward=1`) -> `POSTROUTING` `MASQUERADE` rule, rewriting source IP to the host's IP.
3. **Why Default `bridge` Has No Automatic DNS:** Historically (pre-2016), Docker used `/etc/hosts` injection via deprecated `--link` flags on `docker0`. Changing `/etc/hosts` dynamically across unrelated containers on the shared default bridge caused race conditions and security leaks (every container could discover every other container). Docker intentionally left `bridge` without DNS for backward compatibility and built an embedded DNS server exclusively for **user-defined bridge networks**.

---

## 18. Creating and Using Custom Docker Bridges for Network Isolation

### Beginner Intuition

Instead of plugging every project on your laptop into the same shared `docker0` power strip, you create a **custom bridge network** per project (`docker network create app-net`). Now:
- Containers on `app-net` automatically find each other by **name** (`curl http://api:3000`, `redis://cache:6379`)—no hardcoded IPs!
- Containers in *other* projects cannot even see or reach `app-net`—giving you clean network isolation.

### Intermediate Mechanics: Creating, Connecting, and `--internal` Isolation

```bash
# 1. Create a user-defined bridge network
docker network create --driver bridge app-net

# 2. Launch Redis and Node API on app-net
docker run -d --name cache --network app-net redis:7.4-alpine
docker run -d --name api --network app-net -e REDIS_HOST=cache my-node-app:1.0.0

# 3. Automatic DNS resolution by container name WORKS!
docker exec api ping -c 2 cache

# 4. Create an air-gapped internal network (ZERO internet / outbound access!)
docker network create --driver bridge --internal db-isolated-net
docker run -d --name postgres-db --network db-isolated-net -e POSTGRES_PASSWORD=devpass postgres:16-alpine

# 5. Multi-home an API container onto BOTH networks (acts as gateway between public app-net and private db-isolated-net)
docker network connect db-isolated-net api
```

```mermaid
flowchart LR
    Internet["Internet / Host -p 3000:3000"] <-->|"Public Bridge: app-net"| API["Container: api (Dual-Homed)"]
    API <-->|"Internal Bridge: db-isolated-net (--internal)"| DB["Container: postgres-db (Zero Internet Egress)"]
```

### Very Advanced / Production Internals: Docker's Embedded DNS Server (`127.0.0.11`)

When a container joins a user-defined bridge network, inspect `/etc/resolv.conf` inside it:
```text
nameserver 127.0.0.11
options ndots:0
```
How does `127.0.0.11` work?
1. Inside the container's `NET` namespace, `dockerd` runs an **embedded DNS forwarder** bound to `127.0.0.11` (with `iptables` NAT redirecting UDP/TCP port 53 to an ephemeral port on `127.0.0.11`).
2. **Resolution Flow:**
   - Query for `cache` or `db`? Docker's embedded DNS checks its in-memory map of containers/aliases attached to the same custom network and returns `172.18.0.2` in microseconds!
   - Query for `api.openai.com`? Embedded DNS forwards the request upstream to the host's `/etc/resolv.conf` nameservers (`8.8.8.8` / VPC DNS).
3. **`--internal` Mechanics:** Sets `iptables` `DROP` rules preventing packets from leaving the bridge via the host NIC—perfect for preventing compromised database containers from exfiltrating data to external C2 servers.

---

## 19. Docker Other Modes of Networking

### Beginner Intuition

Bridge networking covers 90% of use cases, but Docker provides four additional network drivers for special performance or topology needs:
- **`host`:** Remove the network wall completely—the container shares your host machine's IP and ports directly.
- **`none`:** Unplug the Ethernet cable completely—zero network access except `localhost`.
- **`overlay`:** Stretch a virtual network across *multiple* physical Docker hosts (Docker Swarm).
- **`macvlan` / `ipvlan`:** Give each container its own real LAN IP address on your physical office/datacenter router.

### Intermediate Mechanics: Driver Comparison & CLI Usage

| Driver | Isolation | Performance | Key Use Case |
| :--- | :--- | :--- | :--- |
| **`bridge`** (default/custom) | Separate `NET` namespace + NAT | Very fast (small NAT overhead) | Standard single-host apps & Compose stacks |
| **`host`** | **None** (shares host `NET` ns) | Native wire speed (zero NAT) | High-PPS proxies, Prometheus node-exporter, SIP/VoIP (`--network host`) |
| **`none`** | Complete network isolation (`lo` only) | N/A | Untrusted code sandboxes, offline batch jobs (`--network none`) |
| **`overlay`** | Multi-host encrypted virtual L2 | Moderate (VXLAN encap/decap) | Multi-node Docker Swarm services |
| **`macvlan`** | Own MAC + LAN IP on physical switch | Near-native | Legacy network appliances requiring DHCP/LAN L2 presence |
| **`ipvlan`** | Shares host MAC, distinct L2/L3 IP | Near-native (bypasses switch MAC limits) | High-density telco/datacenter workloads & AWS/cloud NICs blocking promiscuous MACs |

```bash
# Host mode (Linux only for true host networking; on macOS shares Linux VM netns!)
docker run -d --network host nginx:1.27-alpine

# None mode (air-gapped sandbox for untrusted script evaluation)
docker run --rm --network none python:3.12-slim python -c "print(2 + 2)"
```

### Very Advanced / Production Internals: VXLAN Encapsulation (`overlay`) & `macvlan` vs `ipvlan`

1. **`overlay` (VXLAN):** Wraps Layer-2 Ethernet frames inside Layer-3 UDP packets (port `4789`), shrinking effective MTU from `1500` to `1450` bytes (50-byte VXLAN + outer IP/UDP header). Enabling `--opt encrypted` adds IPsec ESP tunneling across hosts.
2. **`macvlan` Promiscuous Mode Trap:** `macvlan` assigns a unique MAC address to each container sub-interface. Most cloud hypervisors (AWS EC2, VMware vSwitch without promiscuous mode) **drop packets with unknown source MACs**, breaking `macvlan`. **`ipvlan` (L2 or L3 mode)** solves this by reusing the parent NIC's single MAC address across all container IPs.
3. **Host-Mode Note on macOS/Windows:** Because Docker Desktop/Colima runs inside a Linux VM, `--network host` shares the *VM's* network stack—not macOS's `en0`—unless Docker Desktop's explicit Host Networking beta/feature is enabled.

---

## 20. Attaching Host Machine Volumes to Docker Containers for Data Sharing

### Beginner Intuition

Normally, files inside a container are locked inside the container, and files on your laptop stay on your laptop. A **Bind Mount** creates a live two-way portal linking a folder on your host machine (e.g., `./src`) directly to a folder inside the container (`/app/src`).

Edit `server.js` in VS Code on your laptop -> Save -> `nodemon` or `node --watch` inside the container sees the file change instantly and restarts—zero `docker build` needed during active development!

### Intermediate Mechanics: `-v` vs. `--mount type=bind`

```bash
# Legacy shorthand (-v): silently creates an empty host dir if source path has a typo!
docker run -d -p 3000:3000 -v "$(pwd)/src:/app/src:ro" my-node-app:dev

# Modern explicit syntax (--mount): FAILS loudly if host source directory doesn't exist!
docker run -d -p 3000:3000 \
  --mount type=bind,source="$(pwd)/src",target=/app/src \
  my-node-app:dev
```

| Feature | `-v /host:/container` | `--mount type=bind,src=...,dst=...` |
| :--- | :--- | :--- |
| **Missing host directory** | Silently creates an empty `root`-owned folder! | Fails immediately with an explicit error (safer!) |
| **Read-only enforcement** | Append `:ro` | Append `,readonly` |
| **Readability in scripts** | Compact, order-dependent | Self-documenting key=value pairs |

### Very Advanced / Production Internals: macOS VirtioFS Speed & UID/GID Permission Mismatches

1. **Why Bind Mounts Were Historically Slow on macOS (and How VirtioFS Fixed It):**
   On Linux, a bind mount is a near-zero-cost VFS bind operation (`mount --bind`). On macOS, Docker runs inside a Linux VM, so every file stat/read inside a bind mount crosses the VM boundary. Legacy `osxfs` / `gRPC-FUSE` made `npm install` or Next.js HMR painfully slow (10x–30x slower). Modern **VirtioFS** (supported in Docker Desktop, Colima `--mount-type virtiofs`, and OrbStack) maps shared memory directly between macOS and the Linux guest, recovering near-native I/O speeds.
2. **The UID/GID Permission Trap on Linux:**
   Suppose your container runs as `USER node` (`UID 1000`), while your CI runner or host user is `UID 1001` (or `root` creates files inside a bind-mounted output directory). The container gets `EACCES: permission denied` writing to the bind mount, or leaves `root`-owned artifacts on your host workspace.
   - **Fix 1:** Pass `--user "$(id -u):$(id -g)"` at `docker run` time for CLI/build containers.
   - **Fix 2:** Use **Named Volumes** (next topic) for runtime state instead of host bind mounts.

---

## 21. Creating and Managing Custom Named Volumes in Docker for Persistence

### Beginner Intuition

Remember from Topic 5: when a container is deleted (`docker rm`), its writable layer—and any database tables saved inside it—vanishes forever!

A **Named Volume** is a Docker-managed storage vault on your host disk (`/var/lib/docker/volumes/<name>/_data`). You attach it to `/var/lib/postgresql/data` inside a Postgres container. Now you can stop, delete, and upgrade the Postgres container from `16.2` to `16.4`, re-attach the same named volume, and **100% of your database data is still intact**.

### Intermediate Mechanics: Named vs. Anonymous Volumes & Lifecycle

```bash
# 1. Explicitly create a named volume
docker volume create pg_data

# 2. Run PostgreSQL backed by the named volume
docker run -d \
  --name pg-prod \
  -e POSTGRES_PASSWORD=localdevpass \
  -v pg_data:/var/lib/postgresql/data \
  postgres:16-alpine

# 3. Inspect where Docker stores it and list volumes
docker volume ls
docker volume inspect pg_data

# 4. Delete container—DATA SURVIVES in pg_data!
docker rm -f pg-prod

# 5. Re-attach pg_data to a newer container version
docker run -d --name pg-v2 -e POSTGRES_PASSWORD=localdevpass -v pg_data:/var/lib/postgresql/data postgres:16.4-alpine
```

#### Anonymous vs. Named Volumes
- **Anonymous Volume (`-v /var/lib/postgresql/data` or `VOLUME` in Dockerfile):** Docker generates a random 64-char hex name (`a9f4c2...`). Hard to reuse, easily orphaned, and deleted if `docker rm -v` is run.
- **Named Volume (`-v pg_data:/var/lib/postgresql/data`):** Deterministic human name, survives `docker rm`, and cleanly referenced in Docker Compose.

### Very Advanced / Production Internals: Empty Volume Pre-Population & Backup/Restore Container Pattern

1. **Docker's First-Boot Copy Trick (Watch Out!):**
   When you mount a **brand-new empty Named Volume** onto a container path that *already contains files in the image* (like `/app/node_modules` or default config files), Docker **copies the image's files into the empty named volume** on first startup. (Bind mounts do *not* do this—they mask the container folder completely!)
   *Trap:* Once populated, updating the image later will **NOT** overwrite files already stored inside that persistent named volume!
2. **Backing Up & Restoring a Named Volume Without Stopping Docker Engine:**
   Mount the volume into an ephemeral `alpine` container alongside a host backup directory:
   ```bash
   # Backup pg_data -> ./pg_backup.tar.gz
   docker run --rm \
     -v pg_data:/source:ro \
     -v "$(pwd)":/backup \
     alpine:3.20 \
     tar -czf /backup/pg_backup.tar.gz -C /source .

   # Restore ./pg_backup.tar.gz -> new_pg_data
   docker volume create new_pg_data
   docker run --rm \
     -v new_pg_data:/target \
     -v "$(pwd)":/backup:ro \
     alpine:3.20 \
     tar -xzf /backup/pg_backup.tar.gz -C /target
   ```

> [!CAUTION]
> **Never Run `docker system prune --volumes` Lightly in Development or Staging!** Standard `docker system prune` leaves volumes intact, but adding `--volumes` (or `docker volume prune`) permanently wipes every named volume not currently attached to an existing container.

---

## 22. Introduction to Docker Compose

### Beginner Intuition

Running one container with `docker run` is easy. Running a real system—Node.js API + PostgreSQL + Redis + Worker—with four separate 10-line `docker run` commands, manual `docker network create`, and manual `docker volume create` is tedious and error-prone.

**Docker Compose** lets you declare your entire multi-container application in a single YAML file (`compose.yaml` or `docker-compose.yml`) and boot or tear down the entire stack with one command:
```bash
docker compose up -d --build
docker compose logs -f
docker compose down
```

### Intermediate Mechanics: Production-Ready `compose.yaml` (`depends_on` + `service_healthy`, `profiles`, `.env`)

```yaml
services:
  redis:
    image: valkey/valkey:8.0-alpine
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "valkey-cli", "ping"]
      interval: 5s
      timeout: 3s
      retries: 5
    volumes:
      - redis_data:/data

  api:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "${APP_PORT:-3000}:3000"
    environment:
      NODE_ENV: production
      REDIS_URL: redis://redis:6379
    depends_on:
      redis:
        condition: service_healthy   # Waits until healthcheck passes, NOT just container start!
    healthcheck:
      test: ["CMD", "node", "-e", "fetch('http://127.0.0.1:3000/health').then(r => process.exit(r.ok ? 0 : 1))"]
      interval: 10s
      timeout: 3s
      retries: 3
      start_period: 10s

  # Optional debug/admin UI only started when `--profile tools` is passed
  redis-insight:
    image: redis/redisinsight:latest
    profiles: ["tools"]
    ports:
      - "5540:5540"

volumes:
  redis_data:
```

Run with profiles or `.env` overrides:
```bash
# Standard stack (api + redis)
docker compose up -d

# Include optional tools profile
docker compose --profile tools up -d
```

### Very Advanced / Production Internals: `compose.yaml` Precedence, `service_healthy`, and Compose V2

1. **Compose V1 (`docker-compose`) vs. Compose V2 (`docker compose`):** V1 (Python) is deprecated/EOL. Always use Compose V2 (Go plugin integrated into Docker CLI) which uses hyphens in resource names (`proj-api-1`) and supports BuildKit natively.
2. **Why `depends_on` Without `condition: service_healthy` Fails:** By default, `depends_on: [postgres]` only waits for the Postgres *container* to enter `running` state—not for PostgreSQL to finish crash recovery and open TCP port `5432`. Combining `healthcheck` + `condition: service_healthy` eliminates startup race conditions cleanly.
3. **Environment Precedence:** Shell env vars (`APP_PORT=4000 docker compose up`) override `.env` file values, which override YAML defaults (`${APP_PORT:-3000}`). Note: `.env` in the project directory interpolates YAML variables, whereas `env_file:` injects variables *into the container's runtime environment*.

---

## 23. Networking in Docker Compose

### Beginner Intuition

When you run `docker compose up`, Docker automatically creates a **dedicated custom bridge network** for your project (e.g., `myproject_default`) and attaches every service in `compose.yaml` to it. Every service can reach every other service simply by using its **YAML service key** (`redis`, `postgres`, `api`) as the hostname!

### Intermediate Mechanics: Multi-Tier Network Isolation (`frontend` vs. `backend`)

In production-like topologies, you should **never** let a public-facing reverse proxy or frontend container directly reach the database network. Define explicit networks in `compose.yaml`:

```yaml
services:
  nginx:
    image: nginx:1.27-alpine
    ports:
      - "80:80"
    networks:
      - frontend

  api:
    build: .
    networks:
      - frontend
      - backend   # API bridges both tiers!

  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_PASSWORD: ${DB_PASS}
    networks:
      - backend   # Isolated from nginx!

networks:
  frontend:
    driver: bridge
  backend:
    driver: bridge
    internal: true   # Database tier has ZERO internet egress!
```

```mermaid
flowchart LR
    Client["Browser :80"] --> Nginx["nginx (frontend)"]
    Nginx -->|"frontend network"| API["api (frontend + backend)"]
    API -->|"backend (--internal)"| PG["postgres (backend only)"]
    Nginx -.->|"BLOCKED by network isolation"| PG
```

### Very Advanced / Production Internals: Service Aliases, Replicas (`--scale`), and External Networks

1. **DNS Round-Robin for Scaled Services:** If you run `docker compose up -d --scale worker=3`, Docker's embedded DNS `127.0.0.11` registers `worker` with **all 3 container IPs**, returning them in rotated order for basic client load balancing.
2. **Cross-Stack Communication (`external: true`):** To connect two separate `compose.yaml` projects (e.g., a shared observability stack with Prometheus/Grafana), create one shared network (`docker network create obs-net`) and declare it `external: true` in both Compose files.

---

## 24. Volume in Docker Compose

### Beginner Intuition

In Compose, named volumes are declared cleanly in a top-level `volumes:` section so multiple services (or container restarts) can share persistent data.

There is also one **famous Node.js developer Compose pattern** that solves the biggest annoyance of bind mounts: **preserving container `node_modules` while live-reloading local source code**.

### Intermediate Mechanics: Top-Level `volumes:` & The Bind-Mount + `node_modules` Volume Pattern

Suppose you bind-mount your entire repo (`- .:/app`) for hot-reload dev, **and** your host machine either has no `node_modules` or has macOS-compiled `node_modules`. Binding `.:/app` overwrites `/app/node_modules` inside the container!

**The Solution:** Mask `/app/node_modules` with a higher-specificity volume mount:

```yaml
services:
  api-dev:
    build:
      context: .
      target: deps
    command: ["node", "--watch", "server.js"]
    ports:
      - "3000:3000"
    volumes:
      # 1. Live bind-mount source code from host
      - ./app:/app
      # 2. Mask /app/node_modules with a container-managed volume (Linux binaries preserved!)
      - api_node_modules:/app/node_modules

volumes:
  api_node_modules:
```

### Very Advanced / Production Internals: Mount Precedence & Compose Watch

1. **Longest-Path Mount Precedence:** Docker applies mounts in order of target path depth. `/app/node_modules` is deeper than `/app`, so Linux `mount` overlays the `api_node_modules` volume directly *on top* of the bind-mounted `/app` folder.
2. **Modern Alternative — `develop.watch` (Compose v2.22+):** Instead of wrestling with bind-mount OS differences and `node_modules` masking, Compose now offers native file synchronization:
   ```yaml
   services:
     api:
       build: .
       develop:
         watch:
           - action: sync
             path: ./app
             target: /app
             ignore:
               - node_modules/
           - action: rebuild
             path: ./app/package.json
   ```
   Run with `docker compose watch`—source edits sync instantly and `package.json` edits automatically trigger a clean rebuild!

---

## 25. Custom Docker Builds

### Beginner Intuition

Modern Docker builds use **BuildKit**—a high-speed next-generation build engine. Instead of running lines strictly one-by-one and re-downloading npm/pip packages every time `package.json` changes, BuildKit can:
- Run independent build stages in **parallel**.
- Keep a persistent **download cache** (`--mount=type=cache`) on disk across builds so `npm ci` or `apt-get` runs in 2 seconds instead of 45 seconds.
- Build images for **both Intel/AMD servers (`linux/amd64`) and Apple Silicon/AWS Graviton (`linux/arm64`)** from a single command using **`docker buildx`**.

### Intermediate Mechanics: `ARG` vs. `ENV`, `--mount=type=cache`, and Multi-Arch `buildx`

#### `ARG` vs. `ENV` (Build-Time vs. Runtime)
- **`ARG`:** Exists **only during `docker build`** (passed via `--build-arg NODE_ENV=production`). Disappears before `CMD` runs (unless assigned to an `ENV`), though its value *can* still appear in `docker history`—so never use `ARG` for secrets!
- **`ENV`:** Exists **during `docker build` AND inside the running container**.

#### Supercharging `npm` & `apt` with BuildKit Cache Mounts
```dockerfile
# syntax=docker/dockerfile:1.7
FROM node:20.18.0-bookworm-slim AS deps

ARG NPM_REGISTRY=https://registry.npmjs.org/
WORKDIR /app

COPY package.json package-lock.json ./

# Cache mount persists /root/.npm across builds WITHOUT adding cache bytes to the final image layer!
RUN --mount=type=cache,target=/root/.npm \
    npm config set registry "${NPM_REGISTRY}" && \
    npm ci --omit=dev
```

#### Building Multi-Architecture Images with `docker buildx`
```bash
# 1. Create and bootstrap a multi-platform BuildKit builder (required for multi-arch export)
docker buildx create --name multiarch-builder --driver docker-container --use
docker buildx inspect --bootstrap

# 2. Build for BOTH Intel/AMD (ECS x86_64) and ARM64 (Apple Silicon / AWS Graviton) and push Manifest List
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -t ghcr.io/acme-org/orders-api:1.4.2 \
  --push \
  .

# 3. Local-only build for a specific target architecture (loads into local `docker images`)
docker buildx build \
  --platform linux/amd64 \
  -t my-api:amd64-test \
  --load \
  .
```

### Very Advanced / Production Internals: BuildKit LLB DAG, Registry Cache Backends, and Cross-Compilation Speed

```mermaid
flowchart LR
    DF["Dockerfile"] -->|"Frontend Parser"| LLB["LLB (Low-Level Builder DAG)"]
    LLB -->|"Parallel Stage Solver"| S1["Stage: deps (amd64 / arm64)"]
    LLB -->|"Parallel Stage Solver"| S2["Stage: builder"]
    S1 --> Cache["Cache Mounts + Registry Cache (type=gha / type=registry)"]
    S2 --> Cache
    S1 --> Export["OCI Multi-Arch Image Index -> Registry"]
    S2 --> Export
```

1. **Why `--load` Only Works With a Single Platform:** Classic local Docker image store historically struggled with multi-arch manifest lists (unless containerd image store is enabled), so `--load` requires a single `--platform` while `--push` publishes the full multi-platform OCI Index directly to your registry.
2. **Remote CI Layer Caching (`--cache-from` / `--cache-to`):** Ephemeral GitHub Actions runners wipe local disk every job. BuildKit lets you store layer caches externally in GitHub Actions Cache or ECR:
   ```bash
   docker buildx build \
     --cache-from type=gha \
     --cache-to type=gha,mode=max \
     -t ghcr.io/acme-org/orders-api:sha-1234 --push .
   ```
   `mode=max` caches intermediate `builder` stage layers too—not just the final image—cutting CI build times by 60–85%.
3. **QEMU Emulation vs. Native Cross-Compilation:** Running `linux/amd64` `RUN npm run build` via QEMU on an `arm64` host works, but CPU-heavy compilation under QEMU can be 5x–15x slower. For Go/Rust/TypeScript builds, compile on native `$BUILDPLATFORM` (`FROM --platform=$BUILDPLATFORM node:20 AS builder`) and copy pure JS/compiled artifacts into `$TARGETPLATFORM` (`FROM node:20-slim AS runner`)!

> [!TIP]
> **Apple Silicon -> AWS ECS Golden Rule:** If your ECS Fargate Task Definition uses `X86_64` (the default), **always** build with `--platform linux/amd64` (or use AWS Graviton `ARM64` in ECS `runtimePlatform` to match your Mac natively and save ~20% on Fargate compute!).
