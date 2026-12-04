#!/usr/bin/env bash
# Deploy the 0p web server to Google Cloud Run (default MIN_INSTANCES=1 for 0 cold start;
# pass MIN_INSTANCES=0 to scale to zero when idle).
# Usage:
#   PROJECT_ID=my-gcp-project REGION=us-central1 ./webapp/deploy_cloudrun.sh
set -euo pipefail

PROJECT_ID="${PROJECT_ID:?Set PROJECT_ID to your Google Cloud project ID}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-zerop-search}"
REPO="${REPO:-zerop}"
MIN_INSTANCES="${MIN_INSTANCES:-1}"
CPU="${CPU:-2}"
MEMORY="${MEMORY:-2Gi}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:latest"

echo "==> Ensuring Artifact Registry repo ${REPO} exists in ${REGION}..."
gcloud artifacts repositories describe "${REPO}" \
  --location="${REGION}" --project="${PROJECT_ID}" >/dev/null 2>&1 || \
gcloud artifacts repositories create "${REPO}" \
  --repository-format=docker --location="${REGION}" --project="${PROJECT_ID}"

echo "==> Building and pushing ${IMAGE}..."
docker build -f webapp/Dockerfile -t "${IMAGE}" .
docker push "${IMAGE}"

echo "==> Deploying ${SERVICE} to Cloud Run (${REGION}, ${CPU} vCPU / ${MEMORY} RAM, min-instances=${MIN_INSTANCES})..."
gcloud run deploy "${SERVICE}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE}" \
  --platform=managed \
  --allow-unauthenticated \
  --cpu="${CPU}" \
  --memory="${MEMORY}" \
  --concurrency=8 \
  --min-instances="${MIN_INSTANCES}" \
  --max-instances=4 \
  --timeout=60 \
  --set-env-vars="ZEROP_THREADS=${CPU},ZEROP_MAX_PARALLEL=2,ZEROP_VEC3D=0,ZEROP_TM_FAST1=0,ZEROP_MAX_RESIDUES=2500,ZEROP_TRUST_PROXY=1,ZEROP_RATE_LIMIT_RPM=30,ZEROP_CORS_ORIGINS=*"

echo "==> Done! To map a custom domain (free HTTPS on Cloud Run):"
echo "    gcloud beta run domain-mappings create --service=${SERVICE} --domain=search.example.org --region=${REGION} --project=${PROJECT_ID}"
