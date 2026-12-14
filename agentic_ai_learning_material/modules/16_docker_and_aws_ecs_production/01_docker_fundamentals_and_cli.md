# Part 1: Docker Fundamentals, Kernel Internals, and the Docker CLI (Topics 1–9)

> **Chapter Scope:** Why containerization transformed software delivery, what actually happens inside the Linux kernel when you start a container (`namespaces`, `cgroups v2`, `OverlayFS`), how macOS/Windows run Linux containers under the hood, the exact difference between OCI images and containers, and production-grade CLI workflows for running, inspecting, and debugging containers (including exit codes `137`, `143`, and `127`).

---

## Table of Contents

1. [Introduction to Docker and the Rise of Containerization in DevOps](#1-introduction-to-docker-and-the-rise-of-containerization-in-devops)
2. [Real-World Problem That Docker Solves in Modern Development](#2-real-world-problem-that-docker-solves-in-modern-development)
3. [Understanding the Difference Between Docker and Virtual Machines](#3-understanding-the-difference-between-docker-and-virtual-machines)
4. [How to Install Docker on Your System for Local Development](#4-how-to-install-docker-on-your-system-for-local-development)
5. [Docker Containers vs Docker Images: What's the Difference?](#5-docker-containers-vs-docker-images-whats-the-difference)
6. [Introduction to Docker CLI and Commonly Used Commands](#6-introduction-to-docker-cli-and-commonly-used-commands)
7. [Running Docker Containers Using the CLI with Practical Examples](#7-running-docker-containers-using-the-cli-with-practical-examples)
8. [Working with Docker Images Through Command-Line Interface (CLI)](#8-working-with-docker-images-through-command-line-interface-cli)
9. [Exploring Docker Container Commands for Management and Debugging](#9-exploring-docker-container-commands-for-management-and-debugging)

---

## 1. Introduction to Docker and the Rise of Containerization in DevOps

### Beginner Intuition

Before shipping containers were standardized in global trade (1956), loading a cargo ship meant cranes hoisting loose barrels, sacks, and crates of wildly different shapes. Every port needed custom rigging, loading took days, and fragile cargo broke constantly. The **intermodal shipping container** solved this by creating one standard metal box: ships, trains, and trucks only needed to handle the box—never what was inside.

**Docker** (introduced in 2013) did the exact same thing for software. Instead of handing an operations team a raw ZIP file of Python or Node.js code plus a 10-page Word document explaining which OS libraries to install, you package your application **together with its exact runtime, system libraries, binaries, and configuration** into a single portable unit called a **container image**. That same unit runs identically on a developer's MacBook, a GitHub Actions CI runner, and an AWS ECS cluster.

### Intermediate Mechanics: The Three Eras of Server Compute

Software deployment evolved across three major architectural eras:

```mermaid
flowchart LR
    subgraph Era1["Era 1: Bare Metal"]
        H1["Physical Server + Host OS"] --> A1["App A + App B (Shared Libs, Port Conflicts)"]
    end
    subgraph Era2["Era 2: Virtual Machines"]
        H2["Physical Server + Hypervisor"] --> G1["Guest OS 1 + App A"]
        H2 --> G2["Guest OS 2 + App B"]
    end
    subgraph Era3["Era 3: Containers (OCI)"]
        H3["Physical/VM Host + Shared Linux Kernel"] --> C1["Container A (Isolated User Space)"]
        H3 --> C2["Container B (Isolated User Space)"]
    end
```

1. **Bare Metal (1990s–2000s):** One physical server ran one OS. Deploying two apps on the same machine risked library conflicts (e.g., App A needs OpenSSL 1.1, App B needs OpenSSL 3.0) and starved utilization (~10–15% CPU usage).
2. **Virtual Machines (2000s–2010s):** Hypervisors (VMware ESXi, KVM, Xen) sliced one server into isolated VMs. Utilization jumped, **but** every VM carried a full Guest OS (several GBs of disk, 30–90 seconds boot time, and duplicate page-cache memory).
3. **Containers & DevOps (2013–Present):** Docker popularized Linux kernel isolation combined with a developer-friendly build format (`Dockerfile`) and registry distribution (`docker push`/`pull`). Combined with **CI/CD**, containers became the **immutable deployment artifact** bridging Dev and Ops.

### Very Advanced / Production Internals: OCI Standardization and Modern Runtime Stack

Docker is not a single monolithic binary anymore. In 2015, Docker and industry partners created the **Open Container Initiative (OCI)** to standardize two specifications:
- **OCI Image Spec:** Content-addressable JSON manifests, image configs, and compressed tar filesystem layers (`application/vnd.oci.image.manifest.v1+json`).
- **OCI Runtime Spec:** How an unpacked root filesystem (`rootfs`) + `config.json` is spawned by a low-level runtime (`runc` or `crun`).

In production today (including AWS ECS, Kubernetes, and Docker Engine), `docker` sits atop a layered runtime stack:

```text
docker CLI  --(REST over Unix socket /var/run/docker.sock)-->  dockerd
    |
    +--> containerd (image pull, snapshotter, lifecycle via gRPC)
            |
            +--> containerd-shim-runc-v2 (survives dockerd restarts; holds stdio & exit status)
                    |
                    +--> runc (executes clone()/unshare()/pivot_root(), then EXITS!)
                            |
                            +--> Container PID 1 (e.g., node server.js)
```

Notice a subtle production truth: **`runc` does not stay running**. It configures kernel namespaces and cgroups, forks your application process, and immediately exits, leaving `containerd-shim` as the lightweight parent supervisor. That is why you can upgrade or restart `dockerd` without killing live containers (when `--live-restore` is enabled).

---

## 2. Real-World Problem That Docker Solves in Modern Development

### Beginner Intuition

Every software engineer has heard—or uttered—the infamous phrase: **"It works on my machine!"**

Suppose you build a Node.js API on macOS using Node `20.11.0`, an ARM64 `sharp` image-processing binary, and PostgreSQL 16 installed via Homebrew. You push your code to GitHub. Your teammate pulls it on Windows running Node `18.14.0`, and your production Linux server has Node `20.5.0` with an older `glibc` version. Suddenly:
- Native C++ add-ons fail to compile.
- A subtle bug in Node 18's `fetch` implementation breaks production.
- Onboarding a new engineer takes 2 days of debugging `PATH`, `nvm`, `pyenv`, and local database setup.

Docker eliminates **environment drift** by turning the runtime environment itself into version-controlled code.

### Intermediate Mechanics: The "Matrix from Hell" Solved

Before containers, teams suffered from a combinatorial explosion: $N$ applications $\times$ $M$ target environments (Dev laptop, QA staging, CI runner, Prod EC2, On-prem). Docker collapses this into a **single contract**:

| Failure Mode Without Docker | How Docker Solves It |
| :--- | :--- |
| **Language/runtime version skew** (`Node 18` vs `22`) | Pinned in `FROM node:20.18.0-bookworm-slim` |
| **Missing OS shared libraries** (`libvips`, `ffmpeg`, `ca-certificates`) | Installed deterministically in `Dockerfile` |
| **"Snowflake" servers** altered manually via SSH | Replaced wholesale by immutable container replacement |
| **Slow onboarding** (`README` setup scripts breaking) | Single `docker compose up` boots API + DB + Redis in seconds |
| **Multi-service port/library collisions** on one host | Isolated network and mount namespaces per container |

### Very Advanced / Production Internals: Immutability, Determinism, and Supply-Chain Integrity

In high-scale engineering organizations, Docker solves a deeper architectural problem than local convenience: **immutable artifact promotion**.

```mermaid
flowchart LR
    Code["Git Commit SHA a1b2c3"] --> CI["CI Build Once"]
    CI -->|"Generates Digest sha256:9f8e..."| Reg["Container Registry (ECR / GHCR)"]
    Reg -->|"Deploy Exact Digest"| Staging["Staging ECS Cluster"]
    Staging -->|"Promote Same Bytes (No Rebuild!)"| Prod["Production ECS Cluster"]
```

- **Build Once, Run Everywhere (Same Bytes):** You never run `npm install` on a production server. You build **one** OCI image in CI, test that exact `@sha256:...` digest in staging, and promote those **identical bytes** to production.
- **Bit-for-Bit Auditability:** Combined with SBOMs (Software Bill of Materials) and cryptographic signatures (Sigstore `cosign`), SREs can prove *which exact commit, base OS patch level, and dependency tree* is running in every production task.
- **Caveat on "Full Determinism":** Standard `docker build` is *functionally reproducible* rather than strictly bit-identical unless timestamps (`SOURCE_DATE_EPOCH`) and package repo snapshots (`apt` snapshot pinning) are locked, because `apt-get update` fetches the newest packages available at build time.

> [!IMPORTANT]
> **Parity Rule:** Never install packages or edit code inside a running staging/production container. Fix the `Dockerfile`, rebuild the artifact, and roll forward cleanly.

---

## 3. Understanding the Difference Between Docker and Virtual Machines

### Beginner Intuition

Think of a **Virtual Machine (VM)** like building a **standalone detached house**: it has its own foundation, plumbing, electrical panel, roof, and walls. It is completely isolated from the neighbor's house, which is very secure, but building and heating it takes a lot of concrete and energy.

Think of a **Docker container** like a **private apartment inside a modern high-rise building**: every apartment has its own locked door, private rooms, kitchen, and circuit breaker, so tenants cannot walk into each other's living rooms. Yet all apartments share the building's **central foundation, water main, and heating system** (the host **Linux kernel**). Because you do not pour a new concrete foundation for every tenant, spinning up a new container takes **milliseconds** instead of minutes.

### Intermediate Mechanics: Side-by-Side Architecture

```mermaid
flowchart TB
    subgraph VMArch["Virtual Machine Stack (Hardware Virtualization)"]
        VM_App1["App 1 + Bins/Libs"] --> VM_OS1["Guest OS Kernel 1 (Linux/Windows)"]
        VM_App2["App 2 + Bins/Libs"] --> VM_OS2["Guest OS Kernel 2 (Linux/Windows)"]
        VM_OS1 --> Hyp["Hypervisor (KVM / ESXi / Hyper-V)"]
        VM_OS2 --> Hyp
        Hyp --> Host1["Physical Hardware (CPU VT-x / RAM / NIC)"]
    end

    subgraph DockerArch["Docker Container Stack (OS-Level Virtualization)"]
        C_App1["Container 1: App + User-Space Bins/Libs"] --> Eng["containerd / runc -> Host Linux Kernel"]
        C_App2["Container 2: App + User-Space Bins/Libs"] --> Eng
        Eng --> Host2["Physical/Cloud Host Hardware"]
    end
```

| Dimension | Virtual Machine | Docker Container |
| :--- | :--- | :--- |
| **Isolation Boundary** | Hardware-assisted (`Intel VT-x` / `AMD-V`) + Hypervisor | Linux Kernel **Namespaces** + **cgroups** + LSM (`AppArmor`/`SELinux`) + `seccomp` |
| **Kernel** | Each VM boots its **own Guest OS kernel** | All containers on a host **share one Linux kernel** |
| **Boot Time** | 20–90 seconds (BIOS/UEFI + kernel init + systemd) | ~50–500 milliseconds (just `fork()`/`exec()` of PID 1) |
| **Disk Footprint** | Gigabytes per VM image | Tens to hundreds of MBs (shared read-only layers) |
| **Memory Overhead** | High (Guest OS kernel + page tables + static RAM reservation) | Near-zero baseline overhead (processes share host page cache) |
| **OS Flexibility** | Can run Windows VMs on Linux host (and vice versa) | Linux containers require a Linux kernel (Windows/macOS use a lightweight VM) |

### Very Advanced / Production Internals: Namespaces, cgroups v2, and OverlayFS

There is **no such thing as a "container" object inside the Linux kernel**. A container is just a regular Linux process (or process tree) wrapped in three kernel mechanisms:

#### A. Linux Kernel Namespaces (What a process can *see*)
When `runc` spawns a container, it invokes `clone(2)` / `unshare(2)` with specific namespace flags:

| Namespace | Flag | What It Isolates | Practical Effect |
| :--- | :--- | :--- | :--- |
| **PID** | `CLONE_NEWPID` | Process ID tree | Container's main process sees itself as **PID 1**; cannot see host processes |
| **NET** | `CLONE_NEWNET` | Network stack | Private `eth0`, `lo` (`127.0.0.1`), routing table, `iptables` rules, ports |
| **MNT** | `CLONE_NEWNS` | Filesystem mount points | Combined with `pivot_root(2)`, container sees only its own `/` rootfs |
| **UTS** | `CLONE_NEWUTS` | Hostname & NIS domain | Container has its own hostname (usually the 12-char container ID) |
| **IPC** | `CLONE_NEWIPC` | Shared memory, semaphores, msg queues | Prevents cross-container `/dev/shm` or SysV IPC tampering |
| **USER** | `CLONE_NEWUSER` | UID/GID mapping | UID `0` (`root`) inside container can map to unprivileged UID `100000` on host (Rootless Docker) |

*(Modern kernels also include `cgroup` and `time` namespaces.)*

#### B. Control Groups — `cgroups v2` (What a process can *consume*)
Namespaces hide resources; **`cgroups v2`** enforce resource quotas so one noisy container cannot DoS the host:
- **CPU (`cpu.max`):** CFS bandwidth throttling (e.g., `200000 100000` = 2.0 vCPUs max per 100ms period).
- **Memory (`memory.max`, `memory.high`):** Hard cap triggers the kernel **OOM killer** inside that cgroup (`exit code 137`) rather than crashing the host.
- **I/O & PIDs (`io.max`, `pids.max`):** Prevents fork bombs (`:(){ :|:& };:`) from exhausting host PID tables.

#### C. `OverlayFS` (`lowerdir` / `upperdir` / `merged`)
How do 20 containers share the same 100 MB base image without copying 2 GB of disk? **OverlayFS** unions multiple directories into a single mount point:

```text
/var/lib/docker/overlay2/<id>/merged   <-- Container sees THIS unified root "/"
   ^
   |  (Union mount in Linux kernel VFS)
   +-- upperdir  (RW): Container-specific writes & whiteouts (deleted files)
   +-- lowerdir  (RO): Stack of read-only image layers [Layer N : ... : Layer 1]
```

- **Reads:** Checked in `upperdir` first; if absent, served directly from `lowerdir` (shared across all containers using that image, even sharing Linux page-cache RAM!).
- **Writes (Copy-on-Write / CoW):** Modifying an existing file in `lowerdir` triggers `copy_up` into `upperdir` first, leaving the original image layer untouched.
- **Deletes:** Since `lowerdir` is immutable, deleting a base file creates a **whiteout** file (`0/0` char device) in `upperdir` that hides the lower entry.

> [!WARNING]
> **Security Implication of Shared Kernels:** Because containers share the host Linux kernel, a kernel zero-day vulnerability (`dirtypipe`, `CVE` in `io_uring`, etc.) could allow container escape. In multi-tenant untrusted workloads, add defense-in-depth (`seccomp`, AppArmor, `--cap-drop=ALL`) or microVMs like **AWS Firecracker** (which powers AWS Fargate isolation boundaries).

---

## 4. How to Install Docker on Your System for Local Development

### Beginner Intuition

Because Docker containers rely on **Linux kernel features** (`namespaces`, `cgroups`, `OverlayFS`), installing Docker works differently depending on your operating system:
- **On Linux:** Docker runs natively right on top of your OS kernel.
- **On macOS or Windows:** Your laptop does not have a Linux kernel. So every Docker tool on Mac/Windows transparently boots a **tiny, fast Linux Virtual Machine** in the background and connects your local `docker` CLI to it.

### Intermediate Mechanics: OS-by-OS Installation & Architecture

```mermaid
flowchart TB
    subgraph LinuxHost["Linux Host (Native Engine)"]
        CLI_L["docker CLI"] -->|"Unix Socket"| Engine_L["dockerd (Host Linux Kernel)"]
    end

    subgraph MacWin["macOS / Windows Host"]
        CLI_M["docker CLI (Native Mac/Win Binary)"] -->|"Forwarded Socket / VM Bridge"| VM["Lightweight Linux VM (Apple Virtualization / WSL 2)"]
        VM --> Engine_M["dockerd (Inside Linux VM)"]
    end
```

#### 1. Linux (Ubuntu / Debian) — Native Docker Engine (No Desktop Overhead)
Install Docker Engine directly from Docker's official APT repository (never use outdated distro packages like `docker.io` in production):

```bash
# 1. Install prerequisites and Docker GPG key
sudo apt-get update && sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

# 2. Add official Docker apt repository
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
  https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

# 3. Install Engine, CLI, containerd, Buildx, and Compose v2
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

# 4. Allow non-root user to run docker (re-login required; note security implication below!)
sudo usermod -aG docker "$USER"
```

#### 2. macOS (Apple Silicon `arm64` & Intel `amd64`) — Three Options
- **Docker Desktop for Mac:** Official GUI + Kubernetes + Docker Scout + VirtioFS file sharing. Commercial license required for larger enterprises (>250 employees or >$10M revenue).
- **Colima (`brew install colima docker docker-compose docker-buildx`):** Open-source, MIT-licensed, CLI-driven Linux VM via Lima/Apple Virtualization (`vz` + `virtiofs`). Ideal for lightweight headless workflows:
  ```bash
  colima start --cpu 4 --memory 8 --vm-type vz --mount-type virtiofs
  ```
- **OrbStack:** Commercial/free-for-personal macOS-native container/VM runtime using dynamic RAM allocation and ultra-fast VirtioFS + Rosetta `x86_64` emulation on Apple Silicon.

#### 3. Windows — WSL 2 Backend (Recommended)
Install **WSL 2** (`wsl --install`) and either **Docker Desktop for Windows** (using the WSL 2 backend instead of legacy Hyper-V) or install `docker-ce` directly inside an Ubuntu WSL 2 distribution.

### Very Advanced / Production Internals: Socket Permissions, Apple Silicon Emulation, and File Sharing Performance

1. **`docker` Group = Effective Root:** Anyone who can write to `/var/run/docker.sock` can run `docker run -v /:/host alpine chroot /host` and gain instant host `root` access. On shared Linux servers, use **Rootless Docker** (`dockerd-rootless-setuptool.sh`) which leverages `user` namespaces (`uid_map`/`subuid`).
2. **Apple Silicon (`linux/arm64`) vs. Cloud Production (`linux/amd64`):** On M1/M2/M3/M4 Macs, `docker build` defaults to `linux/arm64`. If you push that image to an x86_64 AWS ECS Fargate task, the container will crash immediately with `exec /usr/local/bin/node: exec format error`. Use `docker buildx build --platform linux/amd64` (powered locally by QEMU or Apple Rosetta 2) before pushing to x86_64 clouds.
3. **Verify Your Engine & Context:**
   ```bash
   docker context ls          # Check whether CLI targets default, colima, or desktop-linux
   docker info                # Inspect Storage Driver (overlay2), Cgroup Driver, Architecture
   docker version             # Verify Client + Server API compatibility
   ```

---

## 5. Docker Containers vs Docker Images: What's the Difference?

### Beginner Intuition

In Object-Oriented Programming, a **Class** is a blueprint (`class User`), and an **Object** is a live instance in memory (`alice = User()`). You can create 50 `User` objects from one `User` class, and deleting one object does not erase the class definition.

In Docker:
- **Docker Image = The Class (Read-Only Blueprint).** It sits passively on disk as stacked immutable filesystem layers + metadata JSON.
- **Docker Container = The Running Object (Blueprint + Ephemeral Read-Write Layer + Live Processes).** You can spawn 10 containers from the exact same `nginx:1.27` image. Each container gets its own thin writable scratchpad on top.

### Intermediate Mechanics: Layer Architecture & Copy-on-Write

```mermaid
flowchart BT
    subgraph Image["Docker Image: node:20-slim + my-api:1.0 (Immutable Read-Only Layers)"]
        L1["Layer 1 (RO): Debian Bookworm Base (74 MB)"]
        L2["Layer 2 (RO): Node.js 20 Binary (42 MB)"]
        L3["Layer 3 (RO): npm ci Dependencies (28 MB)"]
        L4["Layer 4 (RO): App Source Code (2 MB)"]
        L1 --> L2 --> L3 --> L4
    end

    subgraph C1["Container A (Running)"]
        RW1["Container Layer A (Read-Write CoW Scratchpad)"]
    end
    subgraph C2["Container B (Running)"]
        RW2["Container Layer B (Read-Write CoW Scratchpad)"]
    end

    L4 --> RW1
    L4 --> RW2
```

- **Shared Storage Efficiency:** If you launch 10 containers from a 146 MB image, disk usage is **146 MB + (10 $\times$ tiny RW deltas)**—not 1.46 GB!
- **Ephemeral State:** Everything written inside a container's RW layer (`/tmp/cache.json`, SQLite files inside `/app`) is **permanently destroyed** when you run `docker rm`. Persistent data must live in **Volumes** or external databases.

### Very Advanced / Production Internals: Content-Addressable OCI Layers (`diff_ids` vs `digest`)

Under the hood, an OCI image is a **Merkle DAG** (content-addressed hash tree):
1. **Layer Tarballs & `chainID`:** Each `RUN` or `COPY` instruction produces a compressed tarball (`sha256` digest over compressed bytes) and an uncompressed `diff_id` (`sha256` over uncompressed tar bytes).
2. **Image Config JSON:** Records `Env`, `Cmd`, `Entrypoint`, `WorkingDir`, `ExposedPorts`, `User`, and the ordered `rootfs.diff_ids`. The hash of this JSON *is* the Image ID you see in `docker images`.
3. **Why Image Layers Are Read-Only:** Because layers are indexed by cryptographic hash, mutating a layer would invalidate its hash and break every downstream container sharing it.
4. **Copy-on-Write Performance Trap:** Modifying a 500 MB database file stored in an image layer forces OverlayFS to copy the *entire 500 MB file* from `lowerdir` to `upperdir` on the very first byte write (`copy_up`), causing huge I/O latency spikes. **Never store mutable data files inside image layers or container RW layers**—always mount a Volume (which bypasses OverlayFS completely!).

---

## 6. Introduction to Docker CLI and Commonly Used Commands

### Beginner Intuition

The `docker` command is your remote control for the Docker Engine. Just like `git` has subcommands (`git status`, `git commit`), `docker` uses a clean **`docker <object> <action>`** grammar:
- `docker container ls` (or shorthand `docker ps`)
- `docker image ls` (or shorthand `docker images`)
- `docker network ls`
- `docker volume ls`

### Intermediate Mechanics: Essential Command Cheat Sheet

| Category | Modern Management Syntax | Classic Shorthand | Purpose |
| :--- | :--- | :--- | :--- |
| **Containers** | `docker container run` | `docker run` | Create + start a new container |
| | `docker container ls -a` | `docker ps -a` | List running (`-a` includes stopped) containers |
| | `docker container exec -it` | `docker exec -it` | Run an interactive command inside a running container |
| | `docker container logs -f` | `docker logs -f` | Stream `stdout`/`stderr` logs |
| | `docker container stop` | `docker stop` | Graceful `SIGTERM` -> wait 10s -> `SIGKILL` |
| | `docker container rm -f` | `docker rm -f` | Delete container (`-f` kills if running) |
| **Images** | `docker image ls` | `docker images` | List local images |
| | `docker image build -t` | `docker build -t` | Build image from `Dockerfile` |
| | `docker image pull` | `docker pull` | Download image from registry |
| | `docker image rm` | `docker rmi` | Delete local image |
| **System** | `docker system df` | — | Show disk used by images, containers, volumes, build cache |
| | `docker system prune -a` | — | Reclaim unused containers, networks, and unreferenced images |

### Very Advanced / Production Internals: CLI -> Daemon Protocol & Formatting

1. **Client-Server Separation (`DOCKER_HOST`):** The `docker` CLI does not run containers itself; it sends HTTP/JSON REST requests to `dockerd` over `/var/run/docker.sock` (or `ssh://user@host` / `tcp://...:2376` with mTLS). Note: `dockerd` has **no built-in auth** on a plain Unix socket—anyone with socket access owns the daemon.
2. **Go-Template Scripting (`--format`):** Production scripts never parse `docker ps` columns with `awk` (columns shift). Always use Go templates or JSON output:
   ```bash
   # Print container name, status, and IP cleanly
   docker ps --format "table {{.Names}}\t{{.Status}}\t{{.RunningFor}}"

   # Machine-readable JSON lines piped to jq
   docker ps --format '{{json .}}' | jq '{name: .Names, state: .State}'
   ```

---

## 7. Running Docker Containers Using the CLI with Practical Examples

### Beginner Intuition

Running a container is like launching an app in a clean room:
- Want a quick throwaway calculator or Linux shell? Run it interactively (`-it`) and auto-clean it when you exit (`--rm`).
- Want a web server running in the background? Run it detached (`-d`) with a friendly name (`--name`) and environment variables (`-e`).

### Intermediate Mechanics: Essential Flags in Action

```bash
# 1. Interactive throwaway container (auto-deleted on exit)
docker run -it --rm alpine:3.20 sh

# 2. Detached background web server with name, port, and env vars
docker run -d \
  --name web-demo \
  -p 8080:80 \
  -e NGINX_HOST=localhost \
  nginx:1.27-alpine

# 3. Verify it is running and responding
docker ps
curl -I http://localhost:8080

# 4. Run a Node.js one-liner without installing Node on host
docker run --rm node:20-alpine node -e "console.log(process.versions)"
```

#### Flag Breakdown
| Flag | Long Form | Meaning & Behavior |
| :--- | :--- | :--- |
| `-d` | `--detach` | Run in background; print full 64-char Container ID |
| `-i` | `--interactive` | Keep `STDIN` open so you can type into the process |
| `-t` | `--tty` | Allocate a pseudo-TTY (terminal formatting, colors, Ctrl-C handling) |
| `--rm` | — | Automatically delete container & its RW layer on exit (never combine with `-d` for long services you want to inspect after a crash!) |
| `-e` | `--env` | Inject single env var (`-e PORT=3000`); prefer `--env-file .env` for multiples |
| `--name` | — | Assign deterministic human name (must be unique per daemon) |
| `-p` | `--publish` | Map host port to container port (`-p 8080:80`) |

### Very Advanced / Production Internals: Resource Quotas (`cgroups`), Restart Policies, and Init Reaper

In production (or when testing memory-constrained ECS limits locally), **never run unconstrained containers**:

```bash
docker run -d \
  --name api-prod-sim \
  --init \
  --memory="512m" \
  --memory-swap="512m" \
  --cpus="1.0" \
  --pids-limit=256 \
  --restart=unless-stopped \
  -e NODE_ENV=production \
  -p 3000:3000 \
  my-api:1.0.0
```

Why each advanced flag matters:
- **`--memory="512m" --memory-swap="512m"`:** Setting `--memory-swap` equal to `--memory` **disables swap** for the container, forcing deterministic OOM behavior identical to AWS ECS Fargate (which has no swap).
- **`--cpus="1.0"`:** Caps CPU quota to 1 full core (`100000` us per `100000` us CFS period) so a busy loop cannot starve sibling containers.
- **`--pids-limit=256`:** Blocks fork-bomb exhaustion of host kernel PID space.
- **`--init`:** Injects `tini` as PID 1 to reap zombie child processes (`SIGCHLD`) and properly forward `SIGTERM` to shells/runtimes.
- **`--restart=unless-stopped` vs `on-failure:5`:** `unless-stopped` restarts on host reboot unless manually stopped; `on-failure:5` caps crash loops after 5 non-zero exits.

---

## 8. Working with Docker Images Through Command-Line Interface (CLI)

### Beginner Intuition

Before you can run a container, Docker needs its image locally. If you run `docker run nginx`, Docker checks your local cache first; if missing, it automatically downloads (`pull`) it from Docker Hub. You can also inspect how an image was built, tag it for a private registry, export it as a `.tar` file for offline servers, and clean up old unused images filling your disk.

### Intermediate Mechanics: Core Image Operations

```bash
# 1. Pull a specific version (avoid mutable :latest in production)
docker pull node:20.18.0-bookworm-slim

# 2. List local images with size and digest
docker images --digests

# 3. Tag an image (creates a pointer/alias, does NOT duplicate bytes!)
docker tag node:20.18.0-bookworm-slim ghcr.io/acme/base-node:20.18.0

# 4. Inspect layer-by-layer build history and sizes
docker history --no-trunc node:20.18.0-bookworm-slim

# 5. Inspect full OCI metadata (Env, Cmd, Architecture, ExposedPorts)
docker image inspect node:20.18.0-bookworm-slim

# 6. Air-gapped transfer: export image to tarball and reload on another machine
docker save -o node-20-slim.tar node:20.18.0-bookworm-slim
docker load -i node-20-slim.tar

# 7. Clean up dangling (<none>) images vs ALL unused images
docker image prune          # Safe: removes only untagged dangling layers
docker image prune -a       # Aggressive: removes any image not used by an existing container
```

### Very Advanced / Production Internals: `save` vs `export`, Dangling Images, and Registry Pinning

1. **`docker save` vs. `docker export` (Classic Trap!):**
   - `docker save` operates on an **Image**: preserves **all layers**, image history, `ENV`, `CMD`, `ENTRYPOINT`, and `WORKDIR`. Reload with `docker load`.
   - `docker export` operates on a **Container**: flattens the merged filesystem into a single tarball and **destroys all metadata (`CMD`, `ENV`, layers)**. Reload with `docker import`. Almost always use `save`/`load` for image transport.
2. **How Dangling (`<none>:<none>`) Images Happen:**
   When you rebuild `my-app:1.0` after changing `server.js`, Docker moves the `my-app:1.0` pointer to the new Image ID. The *old* Image ID no longer has a tag pointing to it, so it becomes `<none>:<none>` ("dangling") until `docker image prune` deletes it.
3. **Immutable Digest Pulling:**
   Even `node:20.18.0-bookworm-slim` can be rebuilt upstream for security patches. For strict reproducibility, pin the manifest digest:
   ```bash
   docker pull node:20.18.0-bookworm-slim@sha256:0123456789abcdef...
   ```

---

## 9. Exploring Docker Container Commands for Management and Debugging

### Beginner Intuition

When a container misbehaves in development or production, you do not guess—you inspect it like a mechanic popping the hood:
- Check what it printed (`docker logs`).
- Step inside while it is running (`docker exec -it`).
- Check if it is hogging CPU/RAM (`docker stats`).
- Check why it suddenly died (`docker inspect` -> Exit Code).

### Intermediate Mechanics: The Production Debugging Toolkit

```bash
# 1. Stream logs with timestamps and last 100 lines
docker logs -f --tail 100 --timestamps api-prod-sim

# 2. Open an interactive shell inside a running container
#    (Use `sh` on Alpine/minimal images where `bash` is not installed)
docker exec -it api-prod-sim sh

# 3. Run a one-off diagnostic command inside the container's network/mount namespace
docker exec api-prod-sim env
docker exec api-prod-sim cat /etc/resolv.conf

# 4. Live CPU, Memory, Network I/O, Block I/O, and PID count
docker stats --no-stream

# 5. View processes inside the container from the host's perspective
docker top api-prod-sim

# 6. Copy files between host and container (even if stopped!)
docker cp api-prod-sim:/app/logs/error.log ./error.log
docker cp ./debug-config.json api-prod-sim:/app/config.json

# 7. Deep JSON inspection: find IP, mounts, health status, OOMKilled, ExitCode
docker inspect --format '{{json .State}}' api-prod-sim | jq .
```

### Very Advanced / Production Internals: Linux Exit Codes (`137`, `143`, `127`, `126`) & Debugging Distroless Containers

When a container exits unexpectedly, `docker inspect <id> --format '{{.State.ExitCode}} {{.State.OOMKilled}}'` tells you the exact kernel reason:

| Exit Code | Formula / Signal | Root Cause | Production Fix |
| :--- | :--- | :--- | :--- |
| **`0`** | Clean exit | Process finished normally (or handled `SIGTERM` cleanly and called `process.exit(0)`) | Expected for jobs; for long-running APIs, check why server returned early |
| **`1`** | Application error | Uncaught exception, syntax error, missing required env var, failed DB connection | Inspect `docker logs <id>` |
| **`126`** | Permission denied | Entrypoint binary exists in `PATH` but lacks `+x` execute bit | Add `RUN chmod +x /app/entrypoint.sh` in Dockerfile |
| **`127`** | Command not found | Binary missing from `$PATH` (or wrong `#!/bin/bash` shebang on Alpine, or CRLF `\r\n` line endings!) | Verify binary path, use `#!/bin/sh`, convert CRLF to LF |
| **`137`** | `128 + 9` (`SIGKILL`) | **OOM Killer** (`OOMKilled: true`) exceeded `--memory` / ECS task memory, OR `docker stop` timed out after 10s and sent `SIGKILL` | Increase memory limit / fix heap leak (`--max-old-space-size`), or fix slow `SIGTERM` handler |
| **`143`** | `128 + 15` (`SIGTERM`) | Container received `SIGTERM` (`docker stop` / ECS drain) and exited without trapping it to return `0` | Normal termination in many runtimes; add graceful shutdown handler if zero-downtime draining is needed |
| **`139`** | `128 + 11` (`SIGSEGV`) | Segmentation fault (often native C++ addon compiled for wrong `libc`: `glibc` vs `musl` on Alpine!) | Rebuild native modules inside matching base image or switch to Debian `slim` |

```mermaid
flowchart TD
    Crash["Container Exited Unexpectedly"] --> CheckState["Run: docker inspect --format '{{.State.ExitCode}} {{.State.OOMKilled}}'"]
    CheckState -->|"OOMKilled == true (137)"| OOM["Kernel OOM Killer: Increase memory limit or profile heap"]
    CheckState -->|"ExitCode == 143 or 137 (OOMKilled false)"| Sig["External Stop / ECS Drain: Check SIGTERM grace period"]
    CheckState -->|"ExitCode == 127 or 126"| PathErr["Missing binary, missing +x, or CRLF shebang"]
    CheckState -->|"ExitCode == 139"| Segfault["SIGSEGV: Native binary ABI mismatch (glibc vs musl or arch)"]
    CheckState -->|"ExitCode == 1..125"| AppLogs["App Crash: Check docker logs --tail 200"]
```

> [!TIP]
> **Debugging `distroless` or Minimal Containers Without a Shell:** Production Distroless images contain *neither `sh` nor `ls`*, so `docker exec -it <id> sh` fails. Instead, attach an ephemeral debug container directly into the target container's PID and Network namespaces:
> ```bash
> docker run -it --rm --pid=container:api-prod --network=container:api-prod busybox:1.36 sh
> ```
> From inside `busybox`, you can run `netstat`, `curl`, `ps`, and `tcpdump` as if you were inside `api-prod`—without ever shipping debugging tools into your production image!
