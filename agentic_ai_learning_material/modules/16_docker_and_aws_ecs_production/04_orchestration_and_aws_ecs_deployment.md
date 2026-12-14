# Part 4: Container Orchestration & AWS ECS Production Deployment (Topics 26–33)

> **Chapter Scope:** Moving from single-host Docker Compose to fault-tolerant cloud orchestration on **Amazon ECS (Fargate)**—covering IAM security boundaries (`ecsTaskExecutionRole` vs. `ecsTaskRole`), ECR lifecycle policies, VPC subnet & NAT/VPC-Endpoint economics, exact Fargate vCPU/RAM matrices, Secrets Manager injection, Application Load Balancer (ALB) Target Group wiring, Deployment Circuit Breakers, exact billing-safe teardown order, and an exhaustive ECS Health Check debugging playbook.

---

## Table of Contents

26. [Introduction to Docker Orchestration and Why It's Crucial for Production](#26-introduction-to-docker-orchestration-and-why-its-crucial-for-production)
27. [Creating and Configuring a New AWS Account for ECS Deployment](#27-creating-and-configuring-a-new-aws-account-for-ecs-deployment)
28. [Setting Up Amazon Elastic Container Registry (ECR) to Push Docker Images](#28-setting-up-amazon-elastic-container-registry-ecr-to-push-docker-images)
29. [Launching and Configuring ECS Clusters to Run Docker Containers](#29-launching-and-configuring-ecs-clusters-to-run-docker-containers)
30. [Defining ECS Tasks and Creating Task Definitions for Container Execution](#30-defining-ecs-tasks-and-creating-task-definitions-for-container-execution)
31. [Deploying ECS Services with Load Balancer for High Availability](#31-deploying-ecs-services-with-load-balancer-for-high-availability)
32. [Cleaning Up AWS ECS and ECR Resources to Avoid Unnecessary Billing](#32-cleaning-up-aws-ecs-and-ecr-resources-to-avoid-unnecessary-billing)
33. [Debugging and Fixing ECS Health Check Failures During Container Deployment](#33-debugging-and-fixing-ecs-health-check-failures-during-container-deployment)

---

## 26. Introduction to Docker Orchestration and Why It's Crucial for Production

### Beginner Intuition

Running `docker compose up -d` on a single cloud VM works great for a hobby project—until:
- That single VM's hardware fails or needs an OS reboot at 3:00 AM (100% downtime!).
- Traffic spikes 5x during a product launch and one container melts down.
- You deploy a new version (`v1.2`) and `docker compose up` drops active user connections for 10 seconds while swapping containers.

A **Container Orchestrator** is an automated fleet manager. You give it a **desired state** (*"Keep 3 healthy copies of `orders-api:1.2.0` running across at least 2 Availability Zones behind a load balancer"*), and the orchestrator continuously reconciles reality to match that goal—restarting crashed containers, spreading replicas across data centers, scaling out under load, and performing zero-downtime rolling upgrades.

### Intermediate Mechanics: Core Orchestrator Responsibilities

```mermaid
flowchart TB
    Desired["Desired State: 3 Healthy Tasks across 2 AZs"] --> Control["Orchestrator Control Plane (ECS Scheduler)"]
    Control -->|"Place Task 1"| AZ1["Availability Zone A"]
    Control -->|"Place Task 2"| AZ2["Availability Zone B"]
    Control -->|"Place Task 3"| AZ1
    Health["ALB + Container Health Checks"] -->|"Task 2 Unhealthy!"| Control
    Control -->|"1. Launch Replacement Task 4 -> 2. Drain & Kill Task 2"| AZ2
```

1. **High Availability & Multi-AZ Scheduling:** Spreads tasks across physically isolated AWS Availability Zones (`us-east-1a`, `us-east-1b`).
2. **Self-Healing:** Detects OOM kills or failed health checks and automatically provisions replacement tasks.
3. **Zero-Downtime Rolling & Blue/Green Deploys:** Boots new `v2` tasks, waits until ALB health checks pass, drains `v1` connections (`SIGTERM` + deregistration delay), then terminates `v1`.
4. **Service Discovery & Auto Scaling:** Registers healthy task IPs dynamically in Load Balancers / Cloud Map DNS and adds/removes tasks based on CPU, memory, or ALB `RequestCountPerTarget`.

### Very Advanced / Production Internals: AWS ECS vs. Amazon EKS (Kubernetes) vs. HashiCorp Nomad

| Dimension | Amazon ECS (Fargate / EC2) | Amazon EKS (Managed Kubernetes) | HashiCorp Nomad |
| :--- | :--- | :--- | :--- |
| **Control Plane Cost** | **$0/month** (free AWS control plane!) | **$73/month** per cluster (`$0.10/hr`) + add-ons | Self-managed Raft servers (binary only) |
| **Operational Complexity** | Low (AWS-native IAM, ALB, CloudWatch built in) | High (CRDs, Ingress controllers, Helm, K8s upgrades every 4 months) | Low-Medium (single binary, pairs with Consul/Vault) |
| **Cloud Portability** | AWS-proprietary API | High (runs on EKS, GKE, AKS, bare metal) | High (multi-cloud + non-containerized binaries/VMs) |
| **Scale Ceiling** | Up to ~5,000 services/cluster, thousands of tasks | Thousands of nodes, rich custom operators/GPUs/AI CRD ecosystem | Tens of thousands of nodes |
| **Best Fit** | Teams all-in on AWS wanting maximum velocity & minimal ops overhead | Platform teams needing K8s ecosystem (ArgoCD, Istio, Ray/vLLM operators) | Mixed VM/binary/container fleets outside K8s |

---

## 27. Creating and Configuring a New AWS Account for ECS Deployment

### Beginner Intuition

Never deploy production workloads using your AWS **Root Account** (the email/password that created the AWS account). The root account has unlimited billing and deletion power—if a key leaks, an attacker can spin up $50,000/day of crypto-mining GPUs in minutes.

Instead:
1. Lock the **Root User** in a vault with **Hardware/App MFA**, and never create Root Access Keys.
2. Create an **IAM User / IAM Identity Center (SSO) role** with scoped permissions for daily CLI work.
3. Set up **AWS Budgets** ($10 / $50 email alerts) on Day 1!

### Intermediate Mechanics: AWS CLI Profiles & Scoped Setup

```bash
# Configure a named profile (never rely blindly on anonymous default!)
aws configure --profile ecs-prod
# AWS Access Key ID: <YOUR_IAM_USER_KEY>
# AWS Secret Access Key: <YOUR_IAM_USER_SECRET>
# Default region name: us-east-1
# Default output format: json

# Verify identity cleanly
aws sts get-caller-identity --profile ecs-prod
export AWS_PROFILE=ecs-prod
export AWS_REGION=us-east-1
```

*(Production best practice: Use **IAM Identity Center (`aws sso login`)** with short-lived STS tokens instead of static long-lived `AKIA...` IAM access keys whenever possible.)*

### Very Advanced / Production Internals: `ecsTaskExecutionRole` vs. `ecsTaskRole` (Critical Distinction!)

One of the most frequently confused concepts in AWS ECS is why a Task Definition has **two** separate IAM role fields (`executionRoleArn` and `taskRoleArn`):

```mermaid
flowchart LR
    subgraph AWSControl["AWS Infrastructure Plane (Before/Outside Your App)"]
        Agent["ECS Agent / Fargate Control Plane"] -->|"Assumes: ecsTaskExecutionRole"| ECR["Pull Image from ECR"]
        Agent -->|"Assumes: ecsTaskExecutionRole"| CW["Ship stdout/stderr to CloudWatch Logs"]
        Agent -->|"Assumes: ecsTaskExecutionRole"| SM["Fetch Secrets Manager -> Inject into Env"]
    end

    subgraph AppContainer["Inside Your Running Container (Node.js App Code)"]
        NodeApp["server.js (AWS SDK)"] -->|"Assumes: ecsTaskRole (via IMDS 169.254.170.2)"| S3["Read/Write S3 Bucket"]
        NodeApp -->|"Assumes: ecsTaskRole"| DDB["Query DynamoDB"]
    end
```

| Role | Who Uses It? | AWS Managed Policy / Permissions | Principle of Least Privilege Rule |
| :--- | :--- | :--- | :--- |
| **`ecsTaskExecutionRole`** (`executionRoleArn`) | **ECS Container Agent** (pulls image, ships logs, resolves Secrets Manager before booting app) | `AmazonECSTaskExecutionRolePolicy` + optional `secretsmanager:GetSecretValue` | Your Node.js code **never** gets these permissions directly (except the injected env vars). |
| **`ecsTaskRole`** (`taskRoleArn`) | **Your Application Code** (`@aws-sdk/client-s3`, etc.) running inside the container | Custom scoped IAM policy (e.g., `s3:GetObject` on `arn:aws:s3:::my-bucket/*`) | **Never** attach `AdministratorAccess` or `PowerUserAccess` to `ecsTaskRole`! If your app has an SSRF vulnerability, attackers hit `http://169.254.170.2$AWS_CONTAINER_CREDENTIALS_RELATIVE_URI` to steal temporary `ecsTaskRole` credentials. |

Create `ecsTaskExecutionRole` via AWS CLI:
```bash
cat <<'EOF' > ecs-trust-policy.json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": { "Service": "ecs-tasks.amazonaws.com" },
      "Action": "sts:AssumeRole"
    }
  ]
}
EOF

aws iam create-role \
  --role-name ecsTaskExecutionRole \
  --assume-role-policy-document file://ecs-trust-policy.json

aws iam attach-role-policy \
  --role-name ecsTaskExecutionRole \
  --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy
```

---

## 28. Setting Up Amazon Elastic Container Registry (ECR) to Push Docker Images

### Beginner Intuition

**Amazon ECR** is your private Docker Hub inside your AWS account. When ECS Fargate boots a container, pulling from private ECR stays inside AWS's high-speed internal network—no Docker Hub rate limits (`429 Too Many Requests`), private IAM access control, and automatic vulnerability scanning.

### Intermediate Mechanics: Create Repo, Authenticate, Tag, and Push (`linux/amd64`)

```bash
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export AWS_REGION=us-east-1
export ECR_REPO=prod-node-api

# 1. Create private ECR repository with scan-on-push and immutable tags (optional)
aws ecr create-repository \
  --repository-name "$ECR_REPO" \
  --image-scanning-configuration scanOnPush=true \
  --region "$AWS_REGION"

# 2. Authenticate Docker CLI to ECR (token expires every 12 hours!)
aws ecr get-login-password --region "$AWS_REGION" | \
  docker login --username AWS --password-stdin "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

# 3. Build explicitly for linux/amd64 (critical if building on Apple Silicon M1/M2/M3/M4!) and push
IMAGE_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}:1.0.0"

docker buildx build \
  --platform linux/amd64 \
  -t "$IMAGE_URI" \
  --push \
  .
```

### Very Advanced / Production Internals: ECR Lifecycle Policies & Tag Immutability

ECR charges ~$0.10/GB-month for stored images. In active CI/CD pipelines pushing 20 builds/day, untagged and stale images quickly accumulate into hundreds of gigabytes.

1. **Automated Lifecycle Policy:** Automatically expire untagged images after 7 days and retain only the last 20 tagged production releases:
   ```bash
   cat <<'EOF' > ecr-lifecycle.json
   {
     "rules": [
       {
         "rulePriority": 1,
         "description": "Expire untagged images older than 7 days",
         "selection": {
           "tagStatus": "untagged",
           "countType": "sinceImagePushed",
           "countUnit": "days",
           "countNumber": 7
         },
         "action": { "type": "expire" }
       },
       {
         "rulePriority": 2,
         "description": "Keep only last 20 tagged images",
         "selection": {
           "tagStatus": "any",
           "countType": "imageCountMoreThan",
           "countNumber": 20
         },
         "action": { "type": "expire" }
       }
     ]
   }
   EOF

   aws ecr put-lifecycle-policy \
     --repository-name "$ECR_REPO" \
     --lifecycle-policy-text file://ecr-lifecycle.json
   ```
2. **Tag Immutability (`--image-tag-mutability IMMUTABLE`):** Prevents CI scripts or humans from overwriting an existing version tag like `:1.0.0`, guaranteeing rollback integrity.

---

## 29. Launching and Configuring ECS Clusters to Run Docker Containers

### Beginner Intuition

An **ECS Cluster** is a logical grouping of compute capacity where your tasks run. You choose between two launch types:
- **AWS Fargate (Serverless Containers):** You just tell AWS *"Run my container with 0.5 vCPU and 1 GB RAM."* AWS provisions an isolated microVM, runs your container, patches the OS, and bills you per second. **Zero EC2 servers to patch or manage!**
- **EC2 Launch Type:** You manage a fleet of EC2 virtual machines (Auto Scaling Groups) running the ECS Agent and pack containers onto them. Cheaper at massive steady scale or when you need custom GPUs/NVMe instance stores, but high ops burden.

### Intermediate Mechanics: Creating the Cluster & CloudWatch Log Group

```bash
# Create ECS cluster with Container Insights enabled (optional observability)
aws ecs create-cluster \
  --cluster-name prod-api-cluster \
  --capacity-providers FARGATE FARGATE_SPOT \
  --default-capacity-provider-strategy capacityProvider=FARGATE,weight=1

# Pre-create CloudWatch Log Group with 14-day retention (prevents infinite log storage bills!)
aws logs create-log-group --log-group-name /ecs/prod-node-api
aws logs put-retention-policy --log-group-name /ecs/prod-node-api --retention-in-days 14
```

### Very Advanced / Production Internals: VPC Subnets, NAT Gateways vs. VPC Endpoints (Major Cost Optimization!)

```mermaid
flowchart TB
    Internet["Internet Users"] --> ALB["Application Load Balancer (Public Subnets: AZ-a, AZ-b)"]
    subgraph PrivateSubnets["Private Subnets (No Public IPs on Tasks!)"]
        Task1["Fargate Task 1 (ENI 10.0.10.12)"]
        Task2["Fargate Task 2 (ENI 10.0.20.15)"]
    end
    ALB -->|"Security Group Chaining"| Task1
    ALB -->|"Security Group Chaining"| Task2
    Task1 -->|"Pull ECR / Ship Logs / Secrets"| Choice{"Egress Path"}
    Choice -->|"Option A: NAT Gateway ($32/mo/AZ + $0.045/GB)"| IGW["Internet Gateway"]
    Choice -->|"Option B: VPC Endpoints (PrivateLink)"| AWSServices["ECR + S3 Gateway + CloudWatch Logs"]
```

**Production Networking & Cost Trade-Off:**
- **Dev/Learning Shortcut:** Running Fargate tasks in **Public Subnets** with `assignPublicIp=ENABLED` lets tasks pull ECR images via the free Internet Gateway—saving the `$32–$65/month` NAT Gateway fee! (Still lock the Task Security Group so *only* the ALB can reach port `3000`.)
- **Production Standard:** Run Fargate tasks in **Private Subnets** (`assignPublicIp=DISABLED`). Beware: if your private subnet has *neither* a NAT Gateway *nor* VPC Endpoints (`com.amazonaws.<region>.ecr.api`, `ecr.dkr`, `s3` Gateway Endpoint, `logs`), Fargate **cannot pull your image** (`CannotPullContainerError`)!
- **Cost Tip:** An **S3 Gateway Endpoint is $0/hour** and eliminates NAT Gateway data-processing charges (`$0.045/GB`) for all ECR image layer downloads (since ECR stores image layers in S3!).

---

## 30. Defining ECS Tasks and Creating Task Definitions for Container Execution

### Beginner Intuition

If a **Docker Image** is a class, and a **`docker run` command** starts an instance, an **ECS Task Definition** is the AWS JSON blueprint equivalent of `docker run` + `compose.yaml`. It declares:
- Which ECR image URI to pull.
- How much CPU and Memory Fargate should allocate.
- Which ports to open (`portMappings`).
- Where logs should go (`awslogs` -> CloudWatch).
- Which secrets to pull securely from AWS Secrets Manager.
- How ECS should verify the container is healthy (`healthCheck`).

### Intermediate Mechanics: Valid Fargate vCPU / RAM Combinations & Complete JSON

Fargate rejects arbitrary RAM values—you **must** pick from AWS's supported vCPU/memory table:

| `cpu` (Units) | vCPU | Allowed `memory` (MiB) |
| :--- | :--- | :--- |
| `256` | 0.25 vCPU | `512`, `1024`, `2048` |
| `512` | 0.5 vCPU | `1024` (1 GB) to `4096` (4 GB) in 1 GB increments |
| `1024` | 1 vCPU | `2048` (2 GB) to `8192` (8 GB) in 1 GB increments |
| `2048` | 2 vCPU | `4096` (4 GB) to `16384` (16 GB) in 1 GB increments |
| `4096` | 4 vCPU | `8192` (8 GB) to `30720` (30 GB) in 1 GB increments |

Example `task-definition.json` (note `awsvpc` mode, `awslogs`, Secrets Manager injection, and `healthCheck`):
```json
{
  "family": "prod-node-api",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "512",
  "memory": "1024",
  "runtimePlatform": {
    "cpuArchitecture": "X86_64",
    "operatingSystemFamily": "LINUX"
  },
  "executionRoleArn": "arn:aws:iam::123456789012:role/ecsTaskExecutionRole",
  "taskRoleArn": "arn:aws:iam::123456789012:role/prodNodeApiTaskRole",
  "containerDefinitions": [
    {
      "name": "node-api",
      "image": "123456789012.dkr.ecr.us-east-1.amazonaws.com/prod-node-api:1.0.0",
      "essential": true,
      "portMappings": [
        {
          "containerPort": 3000,
          "hostPort": 3000,
          "protocol": "tcp"
        }
      ],
      "environment": [
        { "name": "NODE_ENV", "value": "production" },
        { "name": "PORT", "value": "3000" }
      ],
      "secrets": [
        {
          "name": "DATABASE_URL",
          "valueFrom": "arn:aws:secretsmanager:us-east-1:123456789012:secret:prod/api/db-url-AbCdEf"
        }
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/prod-node-api",
          "awslogs-region": "us-east-1",
          "awslogs-stream-prefix": "ecs"
        }
      },
      "healthCheck": {
        "command": [
          "CMD-SHELL",
          "node -e \"fetch('http://127.0.0.1:3000/health').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))\""
        ],
        "interval": 15,
        "timeout": 5,
        "retries": 3,
        "startPeriod": 15
      },
      "stopTimeout": 30
    }
  ]
}
```

Register the revision:
```bash
aws ecs register-task-definition --cli-input-json file://task-definition.json
```

### Very Advanced / Production Internals: `awsvpc` ENIs, `stopTimeout`, and Container vs. ALB Health Checks

1. **`awsvpc` Network Mode:** Every Fargate task gets its **own dedicated Elastic Network Interface (ENI)** with its own private VPC IP address. That is why `hostPort` **must equal** `containerPort` (`3000:3000`), and why you do not have host-port conflicts between tasks.
2. **Two Distinct Health Checks in ECS:**
   - **ECS Container `healthCheck`:** Runs *inside* the container (executed by ECS agent). If it fails, ECS marks the container `UNHEALTHY` and kills/replaces the task. *Caution:* Never rely on `curl` inside minimal/distroless images where `curl` is absent—use `node -e "fetch(...)"`!
   - **ALB Target Group Health Check:** External HTTP probe sent from the ALB ENI over the VPC to the task's private IP (`containerPort`).
3. **`stopTimeout` & Graceful Draining:** Default `stopTimeout` is 30 seconds (max 120s on Fargate). ECS sends `SIGTERM` to PID 1, waits up to `stopTimeout`, then sends `SIGKILL`. Make sure your Node.js app closes keep-alive connections cleanly inside that window!

---

## 31. Deploying ECS Services with Load Balancer for High Availability

### Beginner Intuition

A standalone ECS Task is like a single pet container—if it dies, it stays dead. An **ECS Service** wraps your Task Definition with:
- A **Desired Count** (e.g., `2` or `3` tasks always running).
- An **Application Load Balancer (ALB)** giving users one stable DNS URL (`api.yourdomain.com`) that distributes traffic across healthy tasks.
- **Auto Scaling** to add more tasks automatically when CPU/requests spike.

### Intermediate Mechanics: ALB + Target Group + Security Group Chaining + Service Creation

```mermaid
flowchart LR
    User["HTTPS Client :443"] --> ALB["Application Load Balancer (ALB SG: Allow 80/443 from 0.0.0.0/0)"]
    ALB -->|"Target Group (IP mode, HTTP :3000/health)"| Task1["ECS Task 1 (Task SG: Allow 3000 ONLY from ALB SG)"]
    ALB -->|"Target Group (IP mode, HTTP :3000/health)"| Task2["ECS Task 2 (Task SG: Allow 3000 ONLY from ALB SG)"]
```

#### Step 1: Security Group Chaining (Never Open Task Port `3000` to `0.0.0.0/0`!)
- **`alb-sg`:** Inbound TCP `80`/`443` from `0.0.0.0/0`. Outbound All.
- **`ecs-task-sg`:** Inbound TCP `3000` **Source = `sg-<alb-sg-id>` ONLY!** Outbound All (for ECR/HTTPS APIs).

#### Step 2: Create ALB + IP-Mode Target Group (`--target-type ip` is REQUIRED for `awsvpc` / Fargate!)
```bash
# 1. Create Target Group (MUST be target-type=ip for Fargate!)
TG_ARN=$(aws elbv2 create-target-group \
  --name prod-node-api-tg \
  --protocol HTTP \
  --port 3000 \
  --vpc-id "$VPC_ID" \
  --target-type ip \
  --health-check-path "/health" \
  --health-check-interval-seconds 15 \
  --healthy-threshold-count 2 \
  --unhealthy-threshold-count 3 \
  --matcher HttpCode=200 \
  --query 'TargetGroups[0].TargetGroupArn' --output text)

# 2. Create ALB & HTTP Listener (add HTTPS/ACM cert in production!)
ALB_ARN=$(aws elbv2 create-load-balancer \
  --name prod-node-api-alb \
  --subnets "$PUB_SUBNET_1" "$PUB_SUBNET_2" \
  --security-groups "$ALB_SG_ID" \
  --query 'LoadBalancers[0].LoadBalancerArn' --output text)

aws elbv2 create-listener \
  --load-balancer-arn "$ALB_ARN" \
  --protocol HTTP \
  --port 80 \
  --default-actions Type=forward,TargetGroupArn="$TG_ARN"
```

#### Step 3: Create ECS Service with Deployment Circuit Breaker
```bash
aws ecs create-service \
  --cluster prod-api-cluster \
  --service-name prod-node-api-svc \
  --task-definition prod-node-api \
  --desired-count 2 \
  --launch-type FARGATE \
  --health-check-grace-period-seconds 30 \
  --deployment-configuration "deploymentCircuitBreaker={enable=true,rollback=true},maximumPercent=200,minimumHealthyPercent=100" \
  --network-configuration "awsvpcConfiguration={subnets=[$PRIV_SUBNET_1,$PRIV_SUBNET_2],securityGroups=[$TASK_SG_ID],assignPublicIp=DISABLED}" \
  --load-balancers "targetGroupArn=$TG_ARN,containerName=node-api,containerPort=3000"
```

### Very Advanced / Production Internals: Circuit Breaker, Deregistration Delay, and Target Tracking Auto Scaling

1. **Deployment Circuit Breaker (`enable=true,rollback=true`):** Without this, pushing a broken image that crash-loops causes ECS to retry launching bad tasks *forever*, hanging CI/CD deploys. With Circuit Breaker enabled, ECS detects repeated task failures and **automatically rolls back** to the last healthy Task Definition revision!
2. **`minimumHealthyPercent=100, maximumPercent=200`:** Guarantees **zero capacity drop** during rolling deploys—ECS boots `2` brand-new healthy tasks *before* draining the `2` old tasks.
3. **Target Group Deregistration Delay:** Default is **300 seconds** (5 minutes!), which makes deployments agonizingly slow. Lower it to **`15–30` seconds** (matching your `stopTimeout` and max HTTP request time):
   ```bash
   aws elbv2 modify-target-group-attributes \
     --target-group-arn "$TG_ARN" \
     --attributes Key=deregistration_delay.timeout_seconds,Value=20
   ```
4. **Target Tracking Auto Scaling:**
   Register the service as a scalable target (`minCapacity=2`, `maxCapacity=10`) and attach a Target Tracking policy on `ECSServiceAverageCPUUtilization` (`70%`) or `ALBRequestCountPerTarget` (`1000` req/min/task)—with asymmetric scale-in cooldown (`300s`) vs. scale-out cooldown (`60s`) to prevent flapping.

---

## 32. Cleaning Up AWS ECS and ECR Resources to Avoid Unnecessary Billing

### Beginner Intuition

Deleting an ECS Cluster alone is **not** enough to stop your AWS bill—and in fact AWS will reject deleting a cluster while services are still running. Worse, **NAT Gateways (~$32/mo each), Application Load Balancers (~$16–$22/mo), and unattached Elastic IPs (~$3.60/mo each)** keep billing you 24/7 even when `desired-count = 0`!

### Intermediate Mechanics: Exact Dependency-Safe Teardown Order

```mermaid
flowchart LR
    S1["1. Scale Service desired-count to 0"] --> S2["2. Delete ECS Service (--force)"]
    S2 --> S3["3. Delete ALB Listener & ALB"]
    S3 --> S4["4. Delete Target Group"]
    S4 --> S5["5. Delete ECS Cluster"]
    S5 --> S6["6. Delete NAT Gateways & Release Elastic IPs!"]
    S6 --> S7["7. Delete ECR Repo (--force) & CloudWatch Logs"]
```

Run this exact cleanup sequence (replace names/ARNs with yours):

```bash
# 1. Scale ECS service down to 0 and wait for tasks to drain
aws ecs update-service \
  --cluster prod-api-cluster \
  --service prod-node-api-svc \
  --desired-count 0

aws ecs wait services-stable \
  --cluster prod-api-cluster \
  --services prod-node-api-svc

# 2. Delete the ECS service
aws ecs delete-service \
  --cluster prod-api-cluster \
  --service prod-node-api-svc \
  --force

# 3. Delete ALB (deleting ALB automatically removes its Listeners) and Target Group
aws elbv2 delete-load-balancer --load-balancer-arn "$ALB_ARN"
# Wait ~15s for ALB ENIs to detach before deleting Target Group & Security Groups
sleep 15
aws elbv2 delete-target-group --target-group-arn "$TG_ARN"

# 4. Delete ECS Cluster
aws ecs delete-cluster --cluster prod-api-cluster

# 5. Delete NAT Gateways (if created for this lab) & release Elastic IPs!
# aws ec2 delete-nat-gateway --nat-gateway-id "$NAT_GW_ID"
# Wait until NAT GW state is 'deleted', then:
# aws ec2 release-address --allocation-id "$EIP_ALLOC_ID"

# 6. Delete ECR repository (even if images exist inside via --force)
aws ecr delete-repository --repository-name prod-node-api --force

# 7. Delete CloudWatch Log Group (stops storage charges)
aws logs delete-log-group --log-group-name /ecs/prod-node-api
```

### Very Advanced / Production Internals: Hidden Lingering Cost Audit

Always check **AWS Cost Explorer / Billing Console** and run quick CLI sweeps after teardown:
- **Unattached Elastic IPs (`aws ec2 describe-addresses`):** Often forgotten after deleting a NAT Gateway; AWS bills idle/unassociated EIPs hourly.
- **VPC Interface Endpoints (`aws ec2 describe-vpc-endpoints`):** Interface endpoints (`ecr.api`, `ecr.dkr`, `logs`) cost ~$7.30/month *per AZ*. Delete them if tearing down the whole lab VPC.
- **Task Definition Revisions:** Registered Task Definitions are **free** (metadata only), though you can `deregister-task-definition` + `delete-task-definitions` to keep your account tidy.

---

## 33. Debugging and Fixing ECS Health Check Failures During Container Deployment

### Beginner Intuition

Every engineer deploying to ECS for the first time eventually hits the dreaded loop:
1. Task starts (`PROVISIONING` -> `PENDING` -> `RUNNING`).
2. 45 seconds later, ECS abruptly kills the task (`STOPPED`: *"Task failed ELB health checks in target-group"*), launches a new one, and repeats forever!

Do **not** guess blindly. Every ECS failure leaves an exact forensic trail across **four places**:
1. **ECS Service Events tab** (`aws ecs describe-services --query 'services[0].events[:10]'`)
2. **Stopped Task `stopCode` & `stoppedReason`** (`aws ecs describe-tasks --tasks <task-id>`)
3. **Container Exit Code** (`containers[0].exitCode` & `reason`)
4. **CloudWatch Logs** (`/ecs/prod-node-api`)

### Intermediate Mechanics: Visual Diagnostic Decision Tree

```mermaid
flowchart TD
    Fail["ECS Task Fails / Stops During Deploy"] --> Q1{"Did container even reach RUNNING?"}
    Q1 -->|"No: Stopped in PENDING"| Pending["Check stoppedReason: CannotPullContainerError / Secrets / ResourceInitializationError"]
    Q1 -->|"Yes: Exited quickly with Exit Code != 0"| Crash["Check CloudWatch Logs & Exit Code: 1 / 127 / 137 / 255 / exec format error"]
    Q1 -->|"Yes: Stayed RUNNING, then killed by ELB"| ELB["ALB Target Group Health Check Failed!"]

    Pending --> FixPull["Fix: Missing NAT/VPC Endpoints, missing ECR perms on executionRole, or bad image URI"]
    Crash --> FixCrash["Fix: ARM64 on x86_64 Fargate, missing env var, OOM 137, or PID 1 crash"]
    ELB --> FixELB["Check: 127.0.0.1 bind trap, Task SG ingress from ALB SG, /health path/status, or grace period"]
```

### Very Advanced / Production Internals: The 7 Classic Production Failure Modes & Exact Fixes

| # | Symptom / Exact AWS Error | Root Cause | Exact Verification & Fix |
| :--- | :--- | :--- | :--- |
| **1** | **ALB Health Check Timeout** (`Request timed out` in Target Group) | **The `127.0.0.1` Bind Trap:** App listened on `127.0.0.1:3000` instead of `0.0.0.0:3000`, so packets arriving on the task ENI IP are dropped/refused. | Bind Express/Fastify/Uvicorn to **`0.0.0.0`**. Test locally with `docker run` and verify `ss -tulpn` shows `0.0.0.0:3000`. |
| **2** | **ALB Health Check Timeout** (even when app binds `0.0.0.0`!) | **Security Group Ingress Mismatch:** `ecs-task-sg` does not allow inbound TCP `3000` from `alb-sg` (or subnet NACL blocks ephemeral return ports `1024–65535`). | Add inbound rule on `ecs-task-sg`: Type `Custom TCP`, Port `3000`, Source `sg-<alb-sg-id>`. Ensure `alb-sg` allows outbound traffic to `ecs-task-sg` on `3000`. |
| **3** | **ALB `Health checks failed with these codes: [404]` or `[301]` / `[503]`** | **Target Group Path / Matcher Mismatch:** ALB probes `/` which returns `404` or `301` redirect to HTTPS, while matcher expects `200`. | Point Target Group health check to dedicated `/health` returning HTTP `200 OK` without auth/HTTPS redirect, OR widen matcher carefully (`200`). |
| **4** | **Container killed right after startup before warmup finishes** | **`healthCheckGracePeriodSeconds` Too Short:** App takes 25s to load ML weights or run DB migrations, but Service grace period defaults to `0s` and ALB marks it unhealthy after `2 * 10s`. | Set `--health-check-grace-period-seconds 60` (or `120`) on ECS Service, and `startPeriod` on container `healthCheck`. Keep `/health` (liveness) lightweight and fast! |
| **5** | **`EssentialContainerExited` + CloudWatch Log: `exec /usr/local/bin/node: exec format error`** | **CPU Architecture Mismatch:** Built image on Apple Silicon Mac (`linux/arm64`) and pushed to ECR, while ECS Task Definition specifies `X86_64`. | Rebuild with `docker buildx build --platform linux/amd64 --push ...`, OR switch Task Definition `runtimePlatform.cpuArchitecture` to `ARM64` (Graviton!). |
| **6** | **`CannotPullContainerError` / `ResourceInitializationError: unable to pull secrets or registry auth`** | **Missing Egress or IAM Permissions:** Task in Private Subnet has no NAT Gateway / VPC Endpoints (`ecr.api`, `ecr.dkr`, `s3`, `logs`, `secretsmanager`), OR `executionRoleArn` lacks `AmazonECSTaskExecutionRolePolicy` / `secretsmanager:GetSecretValue`. | Verify private subnet route table -> NAT Gateway (or VPC Endpoints + S3 Gateway), or test in public subnet with `assignPublicIp=ENABLED`. Attach required IAM permissions to `ecsTaskExecutionRole`. |
| **7** | **`EssentialContainerExited` (Exit `1`, `127`, or `137`)** | **PID 1 Crash / OOM:** Missing required env var (`DATABASE_URL`), uncaught startup exception, `CMD` binary not found (`127`), or heap exceeded Fargate `memory` (`137`). | Inspect CloudWatch logs: `aws logs tail /ecs/prod-node-api --since 10m --follow`. Run `aws ecs describe-tasks` to check `containers[0].exitCode` and `stoppedReason`. |

#### Quick Forensic CLI One-Liner for Any Broken ECS Service
```bash
# 1. List the most recent stopped tasks in your cluster
STOPPED_TASK=$(aws ecs list-tasks \
  --cluster prod-api-cluster \
  --desired-status STOPPED \
  --query 'taskArns[0]' --output text)

# 2. Print exact stopCode, stoppedReason, and container exitCode/reason
aws ecs describe-tasks \
  --cluster prod-api-cluster \
  --tasks "$STOPPED_TASK" \
  --query 'tasks[0].{stopCode:stopCode,stoppedReason:stoppedReason,containers:containers[*].{name:name,exitCode:exitCode,reason:reason}}'
```

> [!IMPORTANT]
> **Separate Liveness (`/health`) from Deep Readiness (`/ready`):** Never query heavy external dependencies inside your ALB `/health` endpoint unless you explicitly want an outage in a downstream service (like Redis or a 3rd-party API) to cause ALB to yank **all** your API containers out of rotation simultaneously! Use `/health` for fast local process liveness (`200 OK` in <5 ms) and `/ready` for dependency checks during startup/debugging.
