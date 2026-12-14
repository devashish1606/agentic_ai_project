#!/usr/bin/env bash
# ==============================================================================
# Production Deployment Script: Buildx (linux/amd64) -> ECR -> ECS Fargate
# ==============================================================================
# Required tools: aws (v2), docker (with buildx), python3
#
# Usage:
#   export AWS_REGION=us-east-1
#   export ECS_CLUSTER=prod-api-cluster
#   export ECS_SERVICE=prod-node-api-svc
#   export ECR_REPO=ecs-production-node-api
#   ./deploy_ecs.sh
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Configurable parameters (override via environment variables)
AWS_REGION="${AWS_REGION:-us-east-1}"
ECR_REPO="${ECR_REPO:-ecs-production-node-api}"
ECS_CLUSTER="${ECS_CLUSTER:-prod-api-cluster}"
ECS_SERVICE="${ECS_SERVICE:-prod-node-api-svc}"
TASK_EXECUTION_ROLE_NAME="${TASK_EXECUTION_ROLE_NAME:-ecsTaskExecutionRole}"
TASK_ROLE_NAME="${TASK_ROLE_NAME:-ecsProductionNodeApiTaskRole}"
IMAGE_TAG="${IMAGE_TAG:-$(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)}"
TARGET_PLATFORM="${TARGET_PLATFORM:-linux/amd64}"
TASK_DEF_TEMPLATE="${SCRIPT_DIR}/ecs-task-definition.json"

log() {
  printf '[%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: Required command '$1' not found in PATH." >&2
    exit 1
  fi
}

require_cmd aws
require_cmd docker
require_cmd python3

log "Resolving AWS Account ID in region ${AWS_REGION}..."
AWS_ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
IMAGE_URI="${ECR_REGISTRY}/${ECR_REPO}:${IMAGE_TAG}"

log "Target Image URI : ${IMAGE_URI}"
log "Target Platform  : ${TARGET_PLATFORM}"
log "ECS Cluster/Svc  : ${ECS_CLUSTER} / ${ECS_SERVICE}"

# ------------------------------------------------------------------------------
# 1. Ensure ECR repository and CloudWatch log group exist
# ------------------------------------------------------------------------------
if ! aws ecr describe-repositories --repository-names "$ECR_REPO" --region "$AWS_REGION" >/dev/null 2>&1; then
  log "Creating ECR repository '${ECR_REPO}'..."
  aws ecr create-repository \
    --repository-name "$ECR_REPO" \
    --image-scanning-configuration scanOnPush=true \
    --region "$AWS_REGION" >/dev/null
fi

LOG_GROUP="/ecs/${ECR_REPO}"
if ! aws logs describe-log-groups --log-group-name-prefix "$LOG_GROUP" --region "$AWS_REGION" \
    --query "logGroups[?logGroupName=='${LOG_GROUP}'].logGroupName" --output text | grep -qx "$LOG_GROUP"; then
  log "Creating CloudWatch Log Group '${LOG_GROUP}' with 14-day retention..."
  aws logs create-log-group --log-group-name "$LOG_GROUP" --region "$AWS_REGION"
  aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days 14 --region "$AWS_REGION"
fi

# ------------------------------------------------------------------------------
# 2. Authenticate Docker CLI to Amazon ECR
# ------------------------------------------------------------------------------
log "Logging into ECR registry ${ECR_REGISTRY}..."
aws ecr get-login-password --region "$AWS_REGION" | \
  docker login --username AWS --password-stdin "$ECR_REGISTRY"

# ------------------------------------------------------------------------------
# 3. Build & Push linux/amd64 image using BuildKit / Buildx
#    Explicit --platform prevents Apple Silicon (arm64) 'exec format error' on x86_64 Fargate.
# ------------------------------------------------------------------------------
log "Building and pushing multi-stage Docker image (${TARGET_PLATFORM})..."
docker buildx build \
  --platform "$TARGET_PLATFORM" \
  --build-arg "APP_VERSION=${IMAGE_TAG}" \
  -t "$IMAGE_URI" \
  --push \
  "$SCRIPT_DIR"

# ------------------------------------------------------------------------------
# 4. Render Task Definition JSON safely and register new ECS revision
# ------------------------------------------------------------------------------
RENDERED_TASK_DEF="$(mktemp)"
trap 'rm -f "$RENDERED_TASK_DEF"' EXIT

log "Rendering task definition from ${TASK_DEF_TEMPLATE}..."
python3 - "$TASK_DEF_TEMPLATE" "$RENDERED_TASK_DEF" \
  "$AWS_ACCOUNT_ID" "$AWS_REGION" "$IMAGE_URI" "$IMAGE_TAG" \
  "$TASK_EXECUTION_ROLE_NAME" "$TASK_ROLE_NAME" <<'PYEOF'
import json
import sys

src_path, dst_path, account_id, region, image_uri, image_tag, exec_role, task_role = sys.argv[1:9]

with open(src_path, "r", encoding="utf-8") as f:
    td = json.load(f)

td["executionRoleArn"] = f"arn:aws:iam::{account_id}:role/{exec_role}"
td["taskRoleArn"] = f"arn:aws:iam::{account_id}:role/{task_role}"

for container in td.get("containerDefinitions", []):
    container["image"] = image_uri
    for env in container.get("environment", []):
        if env.get("name") == "APP_VERSION":
            env["value"] = image_tag
    log_opts = container.get("logConfiguration", {}).get("options", {})
    if "awslogs-region" in log_opts:
        log_opts["awslogs-region"] = region

with open(dst_path, "w", encoding="utf-8") as f:
    json.dump(td, f, indent=2)
PYEOF

log "Registering new ECS Task Definition revision..."
NEW_TASK_DEF_ARN="$(aws ecs register-task-definition \
  --region "$AWS_REGION" \
  --cli-input-json "file://${RENDERED_TASK_DEF}" \
  --query 'taskDefinition.taskDefinitionArn' \
  --output text)"

log "Registered: ${NEW_TASK_DEF_ARN}"

# ------------------------------------------------------------------------------
# 5. Trigger zero-downtime rolling update on ECS Service & wait for stability
# ------------------------------------------------------------------------------
log "Updating ECS Service '${ECS_SERVICE}' in cluster '${ECS_CLUSTER}'..."
aws ecs update-service \
  --region "$AWS_REGION" \
  --cluster "$ECS_CLUSTER" \
  --service "$ECS_SERVICE" \
  --task-definition "$NEW_TASK_DEF_ARN" \
  --force-new-deployment >/dev/null

log "Waiting for ECS service to stabilize (circuit breaker active if configured)..."
aws ecs wait services-stable \
  --region "$AWS_REGION" \
  --cluster "$ECS_CLUSTER" \
  --services "$ECS_SERVICE"

log "Deployment succeeded! Live revision: ${NEW_TASK_DEF_ARN}"
