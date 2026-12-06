
#!/usr/bin/env bash

set -euo pipefail

export AWS_PROFILE="ecr-helper"
export AWS_SDK_LOAD_CONFIG=true
export PATH="$PATH:/c/Users/Star/AppData/Local/Programs/Amazon/ECRCredentialHelper"

ECR_URL="403322446914.dkr.ecr.eu-north-1.amazonaws.com"
REPO_URL="${ECR_URL}/waste-classification"

LOCAL_IMAGE="waste-classification"
REMOTE_IMAGE_TAG="${REPO_URL}:v1"

# Build
docker build \
  --platform linux/amd64 \
  --provenance=false \
  -t "$LOCAL_IMAGE" .

# Tag
docker tag "$LOCAL_IMAGE" "$REMOTE_IMAGE_TAG"

# Push
docker push "$REMOTE_IMAGE_TAG"
