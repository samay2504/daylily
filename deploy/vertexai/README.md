# Vertex AI Deployment for Daylily AI Avatar

This directory contains configurations and scripts for deploying Daylily AI Avatar on Google Cloud Vertex AI.

## Overview

Vertex AI provides a managed ML platform that can serve models with GPU acceleration. This is an alternative to Cloud Run for more advanced ML workload management.

## Prerequisites

1. Google Cloud Project with Vertex AI API enabled
2. Service account with appropriate permissions
3. Docker image built and pushed to Artifact Registry

## Deployment Steps

### 1. Enable Required APIs

```bash
gcloud services enable \
    aiplatform.googleapis.com \
    compute.googleapis.com \
    artifactregistry.googleapis.com
```

### 2. Create Vertex AI Model

```bash
# Create model
gcloud ai models upload \
    --display-name="daylily-avatar" \
    --description="Real-time AI avatar generation model" \
    --container-image-uri="gcr.io/PROJECT_ID/daylily:latest" \
    --container-health-route="/health" \
    --container-predict-route="/generate" \
    --container-ports=8000 \
    --region=us-central1
```

### 3. Create Endpoint

```bash
# Create endpoint
gcloud ai endpoints create \
    --display-name="daylily-avatar-endpoint" \
    --region=us-central1
```

### 4. Deploy Model to Endpoint

```bash
# Get model ID and endpoint ID from previous commands
MODEL_ID="your-model-id"
ENDPOINT_ID="your-endpoint-id"

gcloud ai endpoints deploy-model $ENDPOINT_ID \
    --region=us-central1 \
    --model=$MODEL_ID \
    --display-name="daylily-avatar-deployment" \
    --machine-type="n1-standard-4" \
    --accelerator="type=nvidia-tesla-t4,count=1" \
    --min-replica-count=0 \
    --max-replica-count=5
```

## Configuration Files

### model_config.yaml

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: daylily-model-config
data:
  model_name: "daylily-avatar"
  model_version: "1.0.0"
  gpu_type: "nvidia-tesla-t4"
  memory: "8Gi"
  cpu: "4"
```

### deployment_config.yaml

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: daylily-avatar
spec:
  replicas: 1
  selector:
    matchLabels:
      app: daylily-avatar
  template:
    metadata:
      labels:
        app: daylily-avatar
    spec:
      containers:
      - name: daylily-avatar
        image: gcr.io/PROJECT_ID/daylily:latest
        ports:
        - containerPort: 8000
        env:
        - name: LOG_LEVEL
          value: "INFO"
        - name: DEFAULT_MODEL
          value: "segmind/tiny-sd"
        resources:
          requests:
            cpu: "2"
            memory: "4Gi"
            nvidia.com/gpu: 1
          limits:
            cpu: "4"
            memory: "8Gi"
            nvidia.com/gpu: 1
```

## Monitoring and Scaling

### Auto-scaling Configuration

```bash
# Configure auto-scaling based on CPU usage
gcloud ai endpoints update $ENDPOINT_ID \
    --region=us-central1 \
    --update-labels="autoscaling=enabled" \
    --min-replica-count=0 \
    --max-replica-count=10
```

### Monitoring

Access Vertex AI monitoring through the Google Cloud Console:
- Navigate to Vertex AI > Endpoints
- Select your endpoint
- View metrics, logs, and performance data

## Cost Optimization

1. **Use Preemptible Instances**: For development/testing
2. **Auto-scaling**: Set appropriate min/max replica counts
3. **Resource Limits**: Configure CPU/memory limits appropriately
4. **Spot Instances**: Use spot instances for cost savings

## Testing the Deployment

```bash
# Get endpoint URL
ENDPOINT_URL=$(gcloud ai endpoints describe $ENDPOINT_ID --region=us-central1 --format="value(deployedModels[0].serviceAccount)")

# Test health endpoint
curl -X GET "$ENDPOINT_URL/health"

# Test generation endpoint
curl -X POST "$ENDPOINT_URL/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A professional avatar",
    "width": 512,
    "height": 512,
    "num_inference_steps": 20
  }'
```

## Troubleshooting

### Common Issues

1. **GPU Not Available**: Check region availability for GPU types
2. **Image Pull Errors**: Verify Artifact Registry permissions
3. **Health Check Failures**: Ensure container exposes port 8000
4. **Memory Issues**: Increase memory allocation or use CPU offloading

### Debugging Commands

```bash
# View deployment logs
gcloud ai models list --region=us-central1

# Check endpoint status
gcloud ai endpoints describe $ENDPOINT_ID --region=us-central1

# View deployment logs
gcloud logging read "resource.type=vertex_ai_endpoint"
```

## Comparison: Cloud Run vs Vertex AI

| Feature | Cloud Run | Vertex AI |
|---------|-----------|-----------|
| Ease of Setup | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| ML-specific Features | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| Auto-scaling | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| Cost (Low Volume) | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| Cost (High Volume) | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| Monitoring | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| Model Management | ⭐⭐ | ⭐⭐⭐⭐⭐ |

**Recommendation**: 
- Use Cloud Run for simpler deployments and getting started
- Use Vertex AI for production ML workloads requiring advanced features
