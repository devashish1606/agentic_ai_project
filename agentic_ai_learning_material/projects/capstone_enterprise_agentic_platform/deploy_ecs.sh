#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# AWS ECR + ECS Fargate Deployment Script — Enterprise Agentic AI Platform
# ==============================================================================
# Required env vars:
#   AWS_REGION       (default: us-east-1)
#   AWS_ACCOUNT_ID   (required)
#   ECR_REPOSITORY   (default: enterprise-agentic-platform)
#   ECS_CLUSTER      (default: agentic-prod-cluster)
#   ECS_SERVICE      (default: enterprise-agentic-service)
# ==============================================================================

AWS_REGION="${AWS_REGION:-us-east-1}"
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:?Set AWS_ACCOUNT_ID before running deploy_ecs.sh}"
ECR_REPOSITORY="${ECR_REPOSITORY:-enterprise-agentic-platform}"
ECS_CLUSTER="${ECS_CLUSTER:-agentic-prod-cluster}"
ECS_SERVICE="${ECS_SERVICE:-enterprise-agentic-service}"
IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)}"

ECR_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPOSITORY}"
RENDERED_TASK_DEF="$(mktemp)"
trap 'rm -f "${RENDERED_TASK_DEF}"' EXIT

echo "==> [1/6] Ensuring ECR repository exists (${ECR_REPOSITORY})..."
aws ecr describe-repositories \
  --repository-names "${ECR_REPOSITORY}" \
  --region "${AWS_REGION}" >/dev/null 2>&1 || \
aws ecr create-repository \
  --repository-name "${ECR_REPOSITORY}" \
  --image-scanning-configuration scanOnPush=true \
  --region "${AWS_REGION}" >/dev/null

echo "==> [2/6] Authenticating Docker to Amazon ECR..."
aws ecr get-login-password --region "${AWS_REGION}" | \
  docker login --username AWS --password-stdin "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

echo "==> [3/6] Building linux/amd64 production image (${ECR_URI}:${IMAGE_TAG})..."
docker build --platform linux/amd64 -t "${ECR_URI}:${IMAGE_TAG}" -t "${ECR_URI}:latest" .

echo "==> [4/6] Pushing image tags to ECR..."
docker push "${ECR_URI}:${IMAGE_TAG}"
docker push "${ECR_URI}:latest"

echo "==> [5/6] Rendering & registering ECS Fargate task definition..."
sed \
  -e "s|ACCOUNT_ID|${AWS_ACCOUNT_ID}|g" \
  -e "s|AWS_REGION|${AWS_REGION}|g" \
  -e "s|${ECR_URI}:latest|${ECR_URI}:${IMAGE_TAG}|g" \
  ecs-task-definition.json > "${RENDERED_TASK_DEF}"

TASK_DEF_ARN="$(aws ecs register-task-definition \
  --cli-input-json "file://${RENDERED_TASK_DEF}" \
  --region "${AWS_REGION}" \
  --query 'taskDefinition.taskDefinitionArn' \
  --output text)"
echo "Registered task definition: ${TASK_DEF_ARN}"

echo "==> [6/6] Updating ECS service (${ECS_SERVICE}) & waiting for stability..."
aws ecs update-service \
  --cluster "${ECS_CLUSTER}" \
  --service "${ECS_SERVICE}" \
  --task-definition "${TASK_DEF_ARN}" \
  --force-new-deployment \
  --region "${AWS_REGION}" >/dev/null

aws ecs wait services-stable \
  --cluster "${ECS_CLUSTER}" \
  --services "${ECS_SERVICE}" \
  --region "${AWS_REGION}"

echo "Deployment complete! Image=${ECR_URI}:${IMAGE_TAG}, TaskDef=${TASK_DEF_ARN}"
