#!/usr/bin/env bash
set -euo pipefail

export AWS_PROFILE="ecr-helper-process"
export AWS_SDK_LOAD_CONFIG=true
export AWS_PAGER=""
export PATH="$PATH:/c/Users/Star/AppData/Local/Programs/Amazon/ECRCredentialHelper"

AWS_REGION="eu-north-1"
EXPECTED_ACCOUNT="403322446914"

ECR_REGISTRY="${EXPECTED_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com"
ECR_REPOSITORY="waste-classification"
IMAGE_TAG="${1:-release-$(date -u +%Y%m%dT%H%M%SZ)}"

LOCAL_IMAGE="waste-classification:${IMAGE_TAG}"
REMOTE_IMAGE="${ECR_REGISTRY}/${ECR_REPOSITORY}:${IMAGE_TAG}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! "$IMAGE_TAG" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]]; then
    echo "ERROR: Invalid Docker image tag."
    exit 1
fi

for file in Dockerfile lambda_function.py preprocessing.py secure_download.py \
            waste_classifier_mobilenet_v2.onnx waste_classifier_mobilenet_v2.onnx.data; do
    if [[ ! -f "$SCRIPT_DIR/$file" ]]; then
        echo "ERROR: Missing required file: $file"
        exit 1
    fi
done

ACCOUNT_ID=$(aws sts get-caller-identity \
    --query Account --output text)

if [[ "$ACCOUNT_ID" != "$EXPECTED_ACCOUNT" ]]; then
    echo "ERROR: Unexpected AWS account: $ACCOUNT_ID"
    exit 1
fi

ERROR_FILE=$(mktemp)
if aws ecr describe-images \
    --repository-name "$ECR_REPOSITORY" \
    --image-ids imageTag="$IMAGE_TAG" \
    --region "$AWS_REGION" \
    > /dev/null 2>"$ERROR_FILE"; then
    rm -f "$ERROR_FILE"
    echo "ERROR: Image tag already exists: $IMAGE_TAG"
    exit 1
else
    if ! grep -q "ImageNotFoundException" "$ERROR_FILE"; then
        cat "$ERROR_FILE"
        rm -f "$ERROR_FILE"
        exit 1
    fi
    rm -f "$ERROR_FILE"
fi

echo "AWS identity verified: $ACCOUNT_ID"
echo "ECR Credential Helper will authenticate Docker automatically."

echo "Building Lambda container image..."

docker build \
    --platform linux/amd64 \
    --provenance=false \
    -f "$SCRIPT_DIR/Dockerfile" \
    -t "$LOCAL_IMAGE" \
    "$SCRIPT_DIR"

echo "Tagging image..."
docker tag "$LOCAL_IMAGE" "$REMOTE_IMAGE"

echo "Pushing image to ECR..."
docker push "$REMOTE_IMAGE"

echo "Verifying uploaded image..."

aws ecr describe-images \
    --repository-name "$ECR_REPOSITORY" \
    --image-ids imageTag="$IMAGE_TAG" \
    --region "$AWS_REGION" \
    --query 'imageDetails[0].{Tags:imageTags,Digest:imageDigest,PushedAt:imagePushedAt,Size:imageSizeInBytes}' \
    --output table

echo "Image published successfully: $REMOTE_IMAGE"
