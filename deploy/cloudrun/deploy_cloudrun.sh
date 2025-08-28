#!/bin/bash
#
# Deploy Daylily AI Avatar to Google Cloud Run with GPU support
#
# Usage: ./deploy_cloudrun.sh --project PROJECT_ID --image IMAGE_URL [options]
#

set -e

# Default values
REGION="us-central1"
SERVICE_NAME="daylily-avatar"
GPU_TYPE="nvidia-l4"
GPU_COUNT="1"
MEMORY="8Gi"
CPU="4"
MAX_INSTANCES="10"
MIN_INSTANCES="0"
TIMEOUT="300"
CONCURRENCY="10"
PORT="8000"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --project)
            PROJECT_ID="$2"
            shift 2
            ;;
        --image)
            IMAGE_URL="$2"
            shift 2
            ;;
        --region)
            REGION="$2"
            shift 2
            ;;
        --service-name)
            SERVICE_NAME="$2"
            shift 2
            ;;
        --gpu-type)
            GPU_TYPE="$2"
            shift 2
            ;;
        --gpu-count)
            GPU_COUNT="$2"
            shift 2
            ;;
        --memory)
            MEMORY="$2"
            shift 2
            ;;
        --cpu)
            CPU="$2"
            shift 2
            ;;
        --max-instances)
            MAX_INSTANCES="$2"
            shift 2
            ;;
        --min-instances)
            MIN_INSTANCES="$2"
            shift 2
            ;;
        --timeout)
            TIMEOUT="$2"
            shift 2
            ;;
        --help|-h)
            echo "Deploy Daylily AI Avatar to Google Cloud Run with GPU"
            echo ""
            echo "Usage: $0 --project PROJECT_ID --image IMAGE_URL [options]"
            echo ""
            echo "Required arguments:"
            echo "  --project PROJECT_ID    Google Cloud Project ID"
            echo "  --image IMAGE_URL       Container image URL"
            echo ""
            echo "Optional arguments:"
            echo "  --region REGION         Deployment region (default: us-central1)"
            echo "  --service-name NAME     Cloud Run service name (default: daylily-avatar)"
            echo "  --gpu-type TYPE         GPU type (default: nvidia-l4)"
            echo "  --gpu-count COUNT       Number of GPUs (default: 1)"
            echo "  --memory MEMORY         Memory allocation (default: 8Gi)"
            echo "  --cpu CPU               CPU allocation (default: 4)"
            echo "  --max-instances MAX     Maximum instances (default: 10)"
            echo "  --min-instances MIN     Minimum instances (default: 0)"
            echo "  --timeout TIMEOUT       Request timeout in seconds (default: 300)"
            echo ""
            echo "Examples:"
            echo "  $0 --project my-project --image gcr.io/my-project/daylily:latest"
            echo "  $0 --project my-project --image gcr.io/my-project/daylily:v1.0.0 --region europe-west1 --gpu-type nvidia-t4"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Validate required arguments
if [[ -z "$PROJECT_ID" ]]; then
    echo "Error: --project is required"
    echo "Use --help for usage information"
    exit 1
fi

if [[ -z "$IMAGE_URL" ]]; then
    echo "Error: --image is required"
    echo "Use --help for usage information"
    exit 1
fi

echo "🌸 Deploying Daylily AI Avatar to Google Cloud Run"
echo "=================================================="
echo "Project:        $PROJECT_ID"
echo "Image:          $IMAGE_URL"
echo "Region:         $REGION"
echo "Service:        $SERVICE_NAME"
echo "GPU:            $GPU_TYPE (x$GPU_COUNT)"
echo "Memory:         $MEMORY"
echo "CPU:            $CPU"
echo "Max Instances:  $MAX_INSTANCES"
echo "Min Instances:  $MIN_INSTANCES"
echo "Timeout:        ${TIMEOUT}s"
echo ""

# Check if gcloud is installed
if ! command -v gcloud &> /dev/null; then
    echo "Error: gcloud CLI is not installed"
    echo "Please install it from: https://cloud.google.com/sdk/docs/install"
    exit 1
fi

# Check if user is authenticated
if ! gcloud auth list --filter=status:ACTIVE --format="value(account)" | grep -q .; then
    echo "Error: Not authenticated with gcloud"
    echo "Please run: gcloud auth login"
    exit 1
fi

# Set the project
echo "📋 Setting up project..."
gcloud config set project "$PROJECT_ID"

# Enable required APIs
echo "🔧 Enabling required APIs..."
gcloud services enable \
    run.googleapis.com \
    compute.googleapis.com \
    artifactregistry.googleapis.com \
    secretmanager.googleapis.com \
    --quiet

# Check if the region supports GPUs
echo "🌍 Validating region and GPU availability..."
AVAILABLE_GPUS=$(gcloud compute accelerator-types list --filter="zone:$REGION" --format="value(name)" 2>/dev/null || echo "")

if [[ -z "$AVAILABLE_GPUS" ]]; then
    echo "Warning: Could not verify GPU availability in region $REGION"
    echo "Please ensure the region supports the requested GPU type: $GPU_TYPE"
fi

# Create artifact registry if it doesn't exist (for custom images)
if [[ "$IMAGE_URL" == gcr.io/* ]] || [[ "$IMAGE_URL" == *-docker.pkg.dev/* ]]; then
    echo "📦 Checking artifact registry..."
    if [[ "$IMAGE_URL" == *-docker.pkg.dev/* ]]; then
        REGISTRY_NAME=$(echo "$IMAGE_URL" | cut -d'/' -f3)
        REGISTRY_LOCATION=$(echo "$IMAGE_URL" | cut -d'-' -f1 | cut -d'.' -f1)
        
        if ! gcloud artifacts repositories describe "$REGISTRY_NAME" --location="$REGISTRY_LOCATION" &>/dev/null; then
            echo "Creating artifact registry: $REGISTRY_NAME"
            gcloud artifacts repositories create "$REGISTRY_NAME" \
                --repository-format=docker \
                --location="$REGISTRY_LOCATION" \
                --description="Daylily AI Avatar container registry"
        fi
    fi
fi

# Deploy to Cloud Run
echo "🚀 Deploying to Cloud Run..."

# Build the deployment command
DEPLOY_CMD="gcloud run deploy $SERVICE_NAME"
DEPLOY_CMD="$DEPLOY_CMD --image=$IMAGE_URL"
DEPLOY_CMD="$DEPLOY_CMD --region=$REGION"
DEPLOY_CMD="$DEPLOY_CMD --platform=managed"
DEPLOY_CMD="$DEPLOY_CMD --allow-unauthenticated"
DEPLOY_CMD="$DEPLOY_CMD --memory=$MEMORY"
DEPLOY_CMD="$DEPLOY_CMD --cpu=$CPU"
DEPLOY_CMD="$DEPLOY_CMD --gpu-type=$GPU_TYPE"
DEPLOY_CMD="$DEPLOY_CMD --gpu=$GPU_COUNT"
DEPLOY_CMD="$DEPLOY_CMD --max-instances=$MAX_INSTANCES"
DEPLOY_CMD="$DEPLOY_CMD --min-instances=$MIN_INSTANCES"
DEPLOY_CMD="$DEPLOY_CMD --timeout=$TIMEOUT"
DEPLOY_CMD="$DEPLOY_CMD --concurrency=$CONCURRENCY"
DEPLOY_CMD="$DEPLOY_CMD --port=$PORT"

# Environment variables
DEPLOY_CMD="$DEPLOY_CMD --set-env-vars=LOG_LEVEL=INFO"
DEPLOY_CMD="$DEPLOY_CMD --set-env-vars=DEFAULT_MODEL=segmind/tiny-sd"
DEPLOY_CMD="$DEPLOY_CMD --set-env-vars=WORKERS=1"
DEPLOY_CMD="$DEPLOY_CMD --set-env-vars=HOST=0.0.0.0"
DEPLOY_CMD="$DEPLOY_CMD --set-env-vars=PORT=$PORT"

# Add labels for identification
DEPLOY_CMD="$DEPLOY_CMD --labels=app=daylily-avatar,version=production,gpu=enabled"

# Execute deployment
echo "Executing: $DEPLOY_CMD"
eval $DEPLOY_CMD

# Get the service URL
SERVICE_URL=$(gcloud run services describe "$SERVICE_NAME" --region="$REGION" --format="value(status.url)")

echo ""
echo "✅ Deployment completed successfully!"
echo "=================================================="
echo "Service URL:    $SERVICE_URL"
echo "Health Check:   $SERVICE_URL/health"
echo "API Docs:       $SERVICE_URL/docs"
echo "Metrics:        $SERVICE_URL/metrics"
echo ""

# Test the deployment
echo "🧪 Testing deployment..."
echo "Waiting for service to be ready..."
sleep 30

# Health check
echo "Running health check..."
if curl -f -s "$SERVICE_URL/health" > /dev/null; then
    echo "✅ Health check passed"
    
    # Get system info
    echo "Getting system information..."
    curl -s "$SERVICE_URL/system" | jq . || echo "System info retrieved"
    
else
    echo "❌ Health check failed"
    echo "The service may still be starting up. Please check manually:"
    echo "curl $SERVICE_URL/health"
fi

echo ""
echo "🎉 Daylily AI Avatar is now running on Cloud Run!"
echo ""
echo "Next steps:"
echo "1. Test the API: curl $SERVICE_URL/health"
echo "2. View logs: gcloud run services logs read $SERVICE_NAME --region=$REGION"
echo "3. Monitor: https://console.cloud.google.com/run/detail/$REGION/$SERVICE_NAME"
echo ""
echo "To update the deployment, run this script again with a new image."
echo "To delete the service: gcloud run services delete $SERVICE_NAME --region=$REGION"
