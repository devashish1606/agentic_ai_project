# Production Node.js API on Docker, Compose & AWS ECS Fargate

> **Project Goal:** Run a hardened, production-ready Express API locally with multi-stage Docker and Compose (backed by an isolated Valkey/Redis cache), then deploy it to **AWS ECS Fargate** behind an Application Load Balancer with zero-downtime `SIGTERM` connection draining.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph LocalCompose["Local Stack (docker compose up)"]
        ClientL["Client :3000"] -->|"app_frontend_net"| ApiL["api (node:20-slim, read-only, non-root)"]
        ApiL -->|"app_backend_net (--internal)"| Valkey["valkey:8.0-alpine (valkey_data volume)"]
    end

    subgraph AWSECS["AWS Cloud Stack (deploy_ecs.sh)"]
        ClientW["HTTPS Client"] --> ALB["Application Load Balancer (Public Subnets)"]
        ALB -->|"HTTP :3000 /health (SG Chained)"| Fargate["ECS Fargate Tasks (linux/amd64, awsvpc)"]
        Fargate -->|"awslogs"| CW["CloudWatch Logs (/ecs/ecs-production-node-api)"]
        ECR["Amazon ECR (Private Repo)"] -->|"Pull via ecsTaskExecutionRole"| Fargate
    end
```

---

## Project Files

- [app/package.json](app/package.json) — Minimal Express + `redis` dependencies (`node >= 20`).
- [app/server.js](app/server.js) — Binds `0.0.0.0:3000`, exposes `/health` (liveness), `/ready` (readiness + Redis ping), `/` (visit counter), and drains HTTP/Redis connections on `SIGTERM`/`SIGINT`.
- [.dockerignore](.dockerignore) — Excludes `node_modules`, `.git`, `.env`, and deployment manifests from the build context.
- [Dockerfile](Dockerfile) — 2-stage BuildKit Dockerfile (`deps` + `runner`), cache mount (`/root/.npm`), non-root `USER node`, `HEALTHCHECK`, and exec-form `CMD ["node", "server.js"]`.
- [docker-compose.yml](docker-compose.yml) — Boots `api` + `valkey` across `app_frontend_net` and `--internal` `app_backend_net`, with `service_healthy` gating, named volume `valkey_data`, `--read-only`, and `--cap-drop=ALL`.
- [ecs-task-definition.json](ecs-task-definition.json) — Hardened Fargate Task Definition (`512` CPU / `1024` MiB RAM, `awsvpc`, `awslogs`, `readonlyRootFilesystem`, `healthCheck`, `stopTimeout: 30`).
- [deploy_ecs.sh](deploy_ecs.sh) — Automated script that authenticates to ECR, builds & pushes `linux/amd64` via `docker buildx`, registers a new Task Definition revision, and triggers a rolling ECS deploy.

---

## 1. Local Single-Container Build & Security Check

```bash
cd modules/16_docker_and_aws_ecs_production/project_production_nodejs_and_ecs

# 1. Build the multi-stage image with BuildKit
DOCKER_BUILDKIT=1 docker build -t ecs-production-node-api:1.0.0 .

# 2. Verify image size (~130-190 MB vs ~1.1 GB unoptimized) and non-root user
docker images ecs-production-node-api:1.0.0
docker run --rm ecs-production-node-api:1.0.0 id
# Expected: uid=1000(node) gid=1000(node) groups=1000(node)

# 3. Run hardened container (read-only rootfs, no capabilities, 512MB hard RAM cap)
docker run -d \
  --name node-api-solo \
  -p 3000:3000 \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=32m \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  --memory=512m \
  --memory-swap=512m \
  ecs-production-node-api:1.0.0

# 4. Test endpoints
curl -s http://localhost:3000/health | python3 -m json.tool
curl -s http://localhost:3000/ready  | python3 -m json.tool
curl -s http://localhost:3000/       | python3 -m json.tool

# 5. Verify instant graceful SIGTERM shutdown (should exit 0 in < 1 second, NOT 10s SIGKILL!)
time docker stop node-api-solo
docker inspect -f 'ExitCode={{.State.ExitCode}}' node-api-solo
docker rm node-api-solo
```

---

## 2. Full Local Multi-Service Stack with Docker Compose

```bash
# Start Valkey + Node API on isolated networks
docker compose up -d --build

# Watch startup healthchecks and logs
docker compose ps
docker compose logs -f api

# Hit `/` three times to watch Valkey counter increment (`visits: 1, 2, 3`)
for i in 1 2 3; do curl -s http://localhost:3000/ && echo; done

# Tear down containers (preserves valkey_data volume)
docker compose down

# Tear down containers AND wipe persistent valkey_data volume
docker compose down -v
```

---

## 3. Deploying to AWS ECS Fargate

### Prerequisites (One-Time Setup)
Follow [Part 4: Orchestration & AWS ECS Deployment](../04_orchestration_and_aws_ecs_deployment.md) (Topics 27–31) to ensure:
1. `ecsTaskExecutionRole` exists with `AmazonECSTaskExecutionRolePolicy`.
2. `ecsProductionNodeApiTaskRole` exists (scoped IAM role for your app).
3. ECS Cluster (`prod-api-cluster`), ALB + IP Target Group (`--target-type ip`, health path `/health`, port `3000`), and ECS Service (`prod-node-api-svc`) exist.

### Deploy a New Release
```bash
chmod +x deploy_ecs.sh

export AWS_REGION=us-east-1
export ECS_CLUSTER=prod-api-cluster
export ECS_SERVICE=prod-node-api-svc
export ECR_REPO=ecs-production-node-api

./deploy_ecs.sh
```

> [!WARNING]
> **Remember to Tear Down AWS Resources When Finished:** ECS Fargate tasks, ALBs, and NAT Gateways accrue hourly charges. Follow Topic 32 in [04_orchestration_and_aws_ecs_deployment.md](../04_orchestration_and_aws_ecs_deployment.md#32-cleaning-up-aws-ecs-and-ecr-resources-to-avoid-unnecessary-billing) to scale down and delete resources cleanly.
