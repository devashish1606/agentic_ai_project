# Module 16: Docker & AWS ECS Production Deployment

> **Module Goal:** Master containerization from Linux kernel primitives (`namespaces`, `cgroups v2`, `OverlayFS`) through production multi-stage Dockerfiles, secure runtime hardening, Compose multi-tier stacks, BuildKit multi-arch builds, and **end-to-end production deployment on AWS ECS Fargate + Application Load Balancer**—including deep health-check failure debugging and cost-safe teardown.

---

## Visual Curriculum Roadmap

```mermaid
flowchart LR
    P1["Part 1: Docker Internals and CLI (Topics 1-9)"] --> P2["Part 2: Dockerfiles, Ports and Security (Topics 10-16)"]
    P2 --> P3["Part 3: Networking, Volumes, Compose and BuildKit (Topics 17-25)"]
    P3 --> P4["Part 4: Orchestration and AWS ECS Production (Topics 26-33)"]
    P4 --> P5["Hands-On Project: Production Node.js on Docker and ECS"]
```

---

## Quick Navigation

| File | Coverage | Topics | Link |
| :--- | :--- | :--- | :--- |
| **Part 1** | Docker Engine, Kernel Internals & CLI Operations | Topics 1–9 | [01_docker_fundamentals_and_cli.md](01_docker_fundamentals_and_cli.md) |
| **Part 2** | Dockerfiles, Image Optimization, Ports, Registries & Security | Topics 10–16 | [02_dockerfiles_optimization_ports_security.md](02_dockerfiles_optimization_ports_security.md) |
| **Part 3** | Bridge/Overlay Networking, Bind/Named Volumes, Compose & BuildKit | Topics 17–25 | [03_docker_networking_volumes_compose_builds.md](03_docker_networking_volumes_compose_builds.md) |
| **Part 4** | Production Orchestration, IAM, ECR, ECS Fargate, ALB, Teardown & Debugging | Topics 26–33 | [04_orchestration_and_aws_ecs_deployment.md](04_orchestration_and_aws_ecs_deployment.md) |
| **Project** | Production Node.js API + Redis Compose + Multi-Stage Dockerfile + ECS Deploy | End-to-End Lab | [project_production_nodejs_and_ecs/README.md](project_production_nodejs_and_ecs/README.md) |

---

## Complete 33-Topic Syllabus Index

### Part 1: Docker Fundamentals & CLI ([01_docker_fundamentals_and_cli.md](01_docker_fundamentals_and_cli.md))
1. **Introduction to Docker and the Rise of Containerization in DevOps** — From bare metal to VMs to OCI containers and immutable artifacts.
2. **Real-World Problem That Docker Solves in Modern Development** — Eliminating "works on my machine", dependency drift, and environment parity bugs.
3. **Understanding the Difference Between Docker and Virtual Machines** — Hypervisors vs. Linux Kernel Namespaces (`pid`, `net`, `mnt`, `uts`, `ipc`, `user`), `cgroups v2`, and `OverlayFS` (`lowerdir`/`upperdir`/`merged`).
4. **How to Install Docker on Your System for Local Development** — Native Linux Engine vs. macOS/Windows Linux VM architectures (Docker Desktop, Colima, OrbStack).
5. **Docker Containers vs Docker Images: What's the Difference?** — Read-only content-addressable OCI layers + Copy-on-Write (`CoW`) ephemeral container RW layer.
6. **Introduction to Docker CLI and Commonly Used Commands** — Client-daemon REST/Unix socket architecture (`dockerd`, `containerd`, `runc`) and modern object-noun CLI grammar.
7. **Running Docker Containers Using the CLI with Practical Examples** — `-d`, `-it`, `--rm`, `-e`, `--name`, `--memory`, `--cpus`, `--restart`.
8. **Working with Docker Images Through Command-Line Interface (CLI)** — `pull`, `tag`, `history`, `inspect`, `save`/`load`, `prune`, and dangling `<none>` cleanup.
9. **Exploring Docker Container Commands for Management and Debugging** — `exec`, `logs`, `stats`, `top`, `inspect`, `cp`, and exit codes (`137` OOMKilled, `143` SIGTERM, `127` command not found).

### Part 2: Dockerfiles, Optimization, Ports & Security ([02_dockerfiles_optimization_ports_security.md](02_dockerfiles_optimization_ports_security.md))
10. **Creating and Using a Dockerfile to Containerize Node.js Apps** — `FROM`, `WORKDIR`, `COPY`, `RUN`, `ENV`, `EXPOSE`, exec-form `CMD` vs. `ENTRYPOINT`, and PID 1 `SIGTERM` forwarding.
11. **Best Practices to Optimize Docker Images for Speed and Performance** — Cache invalidation order (`package*.json` before source), `.dockerignore`, `npm ci --omit=dev`, Alpine `musl` vs. Debian `slim` vs. Distroless.
12. **Understanding and Implementing Port Mapping in Docker Containers** — `-p host:container`, `docker-proxy`/iptables DNAT, and the `0.0.0.0` vs. `127.0.0.1` loopback trap.
13. **Auto Port Mapping in Docker: Dynamic Exposure of Container Ports** — `-P` ephemeral host ports, `EXPOSE` metadata inspection, and `docker port`.
14. **Publishing Docker Images to Docker Hub or Private Registries** — `docker login`, SemVer vs. mutable `:latest`, `docker push`, OCI manifest lists, and immutable `@sha256:` digests.
15. **Building Optimized Multi-Stage Docker Images for Production Use** — `AS deps`, `AS builder`, `AS runner` shrinking Node.js production images from ~1 GB to ~120 MB.
16. **Security Best Practices for Running Docker Containers Safely** — Non-root `USER`, `--read-only` rootfs, `--cap-drop=ALL`, never baking secrets into `ENV`/`ARG`/layers, BuildKit `--mount=type=secret`, Trivy/Scout CVE scanning.

### Part 3: Networking, Volumes, Compose & Custom Builds ([03_docker_networking_volumes_compose_builds.md](03_docker_networking_volumes_compose_builds.md))
17. **Understanding Docker Bridge Networking for Container Communication** — `docker0`, `veth` pairs, NAT/`iptables`, and why the default bridge lacks automatic DNS.
18. **Creating and Using Custom Docker Bridges for Network Isolation** — `docker network create`, embedded DNS resolver `127.0.0.11`, and `--internal` air-gapped networks.
19. **Docker Other Modes of Networking** — `host`, `none`, `overlay` (VXLAN), `macvlan`, and `ipvlan`.
20. **Attaching Host Machine Volumes to Docker Containers for Data Sharing** — Bind mounts (`-v` vs. `--mount type=bind`), hot-reload workflows, macOS VirtioFS vs. gRPC-FUSE, UID/GID ownership pitfalls.
21. **Creating and Managing Custom Named Volumes in Docker for Persistence** — `docker volume create`, volume lifecycle, anonymous vs. named volumes, backup/restore helper container pattern.
22. **Introduction to Docker Compose** — `compose.yaml`, `depends_on` + `condition: service_healthy`, `profiles`, and `.env` interpolation.
23. **Networking in Docker Compose** — Default project bridge network, service-name DNS, and multi-tier `frontend`/`backend` network segmentation.
24. **Volume in Docker Compose** — Top-level `volumes:`, bind-mount + anonymous/named `node_modules` masking pattern.
25. **Custom Docker Builds** — BuildKit DAG parallelization, `ARG` vs. `ENV`, `--mount=type=cache`, and multi-architecture `docker buildx build --platform linux/amd64,linux/arm64`.

### Part 4: Orchestration & AWS ECS Production ([04_orchestration_and_aws_ecs_deployment.md](04_orchestration_and_aws_ecs_deployment.md))
26. **Introduction to Docker Orchestration and Why It's Crucial for Production** — HA scheduling, self-healing, zero-downtime rolling/blue-green deploys, service discovery, ECS vs. EKS vs. Nomad.
27. **Creating and Configuring a New AWS Account for ECS Deployment** — Root MFA, IAM least-privilege admin/deployer setup, AWS CLI profiles, `ecsTaskExecutionRole` vs. `ecsTaskRole`.
28. **Setting Up Amazon Elastic Container Registry (ECR) to Push Docker Images** — Repository creation, `aws ecr get-login-password`, lifecycle policies for untagged images, `linux/amd64` push.
29. **Launching and Configuring ECS Clusters to Run Docker Containers** — Fargate serverless vs. EC2 launch type, VPC public/private subnets, NAT Gateway vs. VPC Interface/Gateway Endpoints cost tradeoffs.
30. **Defining ECS Tasks and Creating Task Definitions for Container Execution** — JSON schema, valid Fargate vCPU/RAM matrix, `portMappings`, `awsvpc` mode, `awslogs`, AWS Secrets Manager injection, `healthCheck`.
31. **Deploying ECS Services with Load Balancer for High Availability** — ALB, Target Groups, Security Group chaining (`ALB SG -> Task SG`), Desired Count, Deployment Circuit Breaker, Target Tracking Auto Scaling.
32. **Cleaning Up AWS ECS and ECR Resources to Avoid Unnecessary Billing** — Exact dependency-safe teardown order to avoid orphaned NAT Gateways, Elastic IPs, and ALBs.
33. **Debugging and Fixing ECS Health Check Failures During Container Deployment** — Production troubleshooting playbook covering `127.0.0.1` bind trap, SG rules, Target Group mismatch, `healthCheckGracePeriodSeconds`, `exec format error`, `CannotPullContainerError`, and `EssentialContainerExited`.

---

## Hands-On Project Structure

```text
project_production_nodejs_and_ecs/
├── README.md                  # Local Docker, Compose, Multi-stage & AWS ECS guide
├── .dockerignore              # Excludes node_modules, .git, .env, logs
├── Dockerfile                 # Multi-stage BuildKit + non-root node + HEALTHCHECK
├── docker-compose.yml         # Node.js app + Valkey/Redis on isolated bridge network
├── ecs-task-definition.json   # Production Fargate task definition (awsvpc, awslogs)
├── deploy_ecs.sh              # Buildx linux/amd64 -> ECR push -> ECS rolling deploy
└── app/
    ├── package.json           # Express production app dependencies & scripts
    └── server.js              # 0.0.0.0 bind, /health, /ready, graceful SIGTERM drain
```

> [!TIP]
> **How to Study This Module:** Read Parts 1–3 with a local terminal open and run the CLI experiments against real containers. Then complete the `project_production_nodejs_and_ecs/` stack locally with `docker compose up --build` before reading Part 4 and deploying (or dry-running) to AWS ECS.
