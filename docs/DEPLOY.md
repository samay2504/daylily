# Daylily AI Avatar - Deployment Guide

This guide provides step-by-step instructions for deploying Daylily AI Avatar to production environments.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Google Cloud Run Deployment](#google-cloud-run-deployment)
3. [Vertex AI Deployment](#vertex-ai-deployment)
4. [Environment Configuration](#environment-configuration)
5. [Monitoring and Logging](#monitoring-and-logging)
6. [Troubleshooting](#troubleshooting)
7. [Security Considerations](#security-considerations)

## Prerequisites

### Required Tools

- [Google Cloud SDK](https://cloud.google.com/sdk/docs/install)
- [Docker](https://docs.docker.com/get-docker/)
- [Git](https://git-scm.com/downloads)

### Google Cloud Setup

1. **Create or select a Google Cloud Project**:
   ```bash
   gcloud projects create your-project-id
   gcloud config set project your-project-id
   ```

2. **Enable billing** for your project in the [Google Cloud Console](https://console.cloud.google.com/billing)

3. **Enable required APIs**:
   ```bash
   gcloud services enable \
       run.googleapis.com \
       compute.googleapis.com \
       artifactregistry.googleapis.com \
       secretmanager.googleapis.com \
       aiplatform.googleapis.com
   ```

4. **Set up authentication**:
   ```bash
   gcloud auth login
   gcloud auth application-default login
   ```

### IAM Permissions

Ensure your account has the following IAM roles:
- Cloud Run Admin
- Artifact Registry Admin
- Service Account User
- Storage Admin
- AI Platform Admin (for Vertex AI)

## Google Cloud Run Deployment

### Option 1: Quick Deployment Script

Use the provided deployment script for easy setup:

```bash
# Clone the repository
git clone <repository-url>
cd daylily-avatar

# Make the script executable
chmod +x deploy/cloudrun/deploy_cloudrun.sh

# Deploy with default settings
./deploy/cloudrun/deploy_cloudrun.sh \
  --project your-project-id \
  --image gcr.io/your-project-id/daylily:latest
```

### Option 2: Manual Deployment

#### Step 1: Build and Push Container Image

```bash
# Build the GPU-optimized Docker image
docker build -f docker/Dockerfile.gpu -t gcr.io/your-project-id/daylily:latest .

# Configure Docker for Google Cloud
gcloud auth configure-docker

# Push the image
docker push gcr.io/your-project-id/daylily:latest
```

#### Step 2: Deploy to Cloud Run

```bash
gcloud run deploy daylily-avatar \
  --image gcr.io/your-project-id/daylily:latest \
  --region us-central1 \
  --platform managed \
  --allow-unauthenticated \
  --memory 8Gi \
  --cpu 4 \
  --gpu-type nvidia-l4 \
  --gpu 1 \
  --max-instances 10 \
  --min-instances 0 \
  --timeout 300 \
  --concurrency 10 \
  --port 8000 \
  --set-env-vars LOG_LEVEL=INFO,DEFAULT_MODEL=segmind/tiny-sd \
  --labels app=daylily-avatar,version=production,gpu=enabled
```

#### Step 3: Verify Deployment

```bash
# Get the service URL
SERVICE_URL=$(gcloud run services describe daylily-avatar --region us-central1 --format="value(status.url)")

# Test the health endpoint
curl "$SERVICE_URL/health"

# Test the generation endpoint
curl -X POST "$SERVICE_URL/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A professional avatar",
    "width": 512,
    "height": 512,
    "num_inference_steps": 20
  }'
```

### Option 3: CI/CD with Cloud Build

Use the provided Cloud Build configuration:

```bash
# Submit build using Cloud Build
gcloud builds submit \
  --config deploy/cloudrun/cloudbuild.yaml \
  --substitutions _SERVICE_NAME=daylily-avatar,_REGION=us-central1
```

## Vertex AI Deployment

For advanced ML workload management, deploy using Vertex AI:

### Step 1: Create Model

```bash
gcloud ai models upload \
  --display-name="daylily-avatar" \
  --description="Real-time AI avatar generation model" \
  --container-image-uri="gcr.io/your-project-id/daylily:latest" \
  --container-health-route="/health" \
  --container-predict-route="/generate" \
  --container-ports=8000 \
  --region=us-central1
```

### Step 2: Create Endpoint

```bash
gcloud ai endpoints create \
  --display-name="daylily-avatar-endpoint" \
  --region=us-central1
```

### Step 3: Deploy Model to Endpoint

```bash
# Get model and endpoint IDs from previous commands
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

## Environment Configuration

### Required Environment Variables

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `LOG_LEVEL` | Logging level | `INFO` | No |
| `DEFAULT_MODEL` | Default model to load | `segmind/tiny-sd` | No |
| `WORKERS` | Number of worker processes | `1` | No |
| `HOST` | Host to bind to | `0.0.0.0` | No |
| `PORT` | Port to bind to | `8000` | No |
| `CUDA_VISIBLE_DEVICES` | GPU devices to use | `0` | No |

### Secret Management

Store sensitive configuration in Google Secret Manager:

```bash
# Create secrets
echo "your-api-key" | gcloud secrets create api-key --data-file=-
echo "your-model-token" | gcloud secrets create model-token --data-file=-

# Grant access to Cloud Run service
gcloud secrets add-iam-policy-binding api-key \
  --member="serviceAccount:your-service-account@your-project.iam.gserviceaccount.com" \
  --role="roles/secretmanager.secretAccessor"
```

### Configuration in Cloud Run

```bash
# Deploy with secrets
gcloud run deploy daylily-avatar \
  --image gcr.io/your-project-id/daylily:latest \
  --set-secrets API_KEY=api-key:latest,MODEL_TOKEN=model-token:latest \
  --set-env-vars LOG_LEVEL=INFO \
  # ... other options
```

## Monitoring and Logging

### Cloud Logging

View logs in the Google Cloud Console or use gcloud:

```bash
# Stream logs
gcloud run services logs tail daylily-avatar --region us-central1

# View specific log entries
gcloud logging read "resource.type=cloud_run_revision AND resource.labels.service_name=daylily-avatar" \
  --limit 50 \
  --format json
```

### Cloud Monitoring

Set up monitoring and alerting:

1. **Create alerting policy**:
   ```bash
   gcloud alpha monitoring policies create \
     --policy-from-file=monitoring/alerting-policy.yaml
   ```

2. **Create dashboard**:
   - Go to [Cloud Monitoring](https://console.cloud.google.com/monitoring)
   - Create custom dashboard
   - Add charts for CPU, memory, request latency, and error rate

### Prometheus Metrics

The service exposes Prometheus metrics at `/metrics`:

- `daylily_requests_total`: Total number of requests
- `daylily_request_duration_seconds`: Request duration histogram
- `daylily_inference_duration_seconds`: Inference duration histogram
- `daylily_active_connections`: Active WebSocket connections
- `daylily_gpu_memory_usage_bytes`: GPU memory usage

## Troubleshooting

### Common Issues

#### 1. GPU Not Available

**Symptoms**: Service starts but uses CPU, slow inference times

**Solutions**:
- Check if the region supports the requested GPU type
- Verify GPU quota in your project
- Try a different GPU type (nvidia-t4 instead of nvidia-l4)

```bash
# Check available GPU types in region
gcloud compute accelerator-types list --filter="zone:us-central1"

# Check GPU quota
gcloud compute regions describe us-central1
```

#### 2. Cold Start Timeout

**Symptoms**: 504 errors during cold starts

**Solutions**:
- Increase timeout to 300+ seconds
- Optimize container image size
- Use min-instances > 0 for warm instances

```bash
# Update timeout
gcloud run services update daylily-avatar \
  --region us-central1 \
  --timeout 300
```

#### 3. Memory Issues

**Symptoms**: Container killed, out of memory errors

**Solutions**:
- Increase memory allocation
- Enable CPU offloading in model config
- Use smaller model variants

```bash
# Increase memory
gcloud run services update daylily-avatar \
  --region us-central1 \
  --memory 16Gi
```

#### 4. Image Pull Errors

**Symptoms**: Failed to pull container image

**Solutions**:
- Verify image exists in registry
- Check IAM permissions for Artifact Registry
- Ensure image is built for correct architecture

```bash
# Check if image exists
gcloud container images list --repository=gcr.io/your-project-id

# Verify permissions
gcloud projects add-iam-policy-binding your-project-id \
  --member="serviceAccount:your-service-account@your-project.iam.gserviceaccount.com" \
  --role="roles/artifactregistry.reader"
```

### Debugging Commands

```bash
# Check service status
gcloud run services describe daylily-avatar --region us-central1

# View recent logs
gcloud run services logs read daylily-avatar --region us-central1 --limit 100

# Test connectivity
gcloud run services describe daylily-avatar --region us-central1 --format="value(status.url)" | xargs curl -I

# Check resource usage
gcloud monitoring metrics list --filter="resource.type=cloud_run_revision"
```

### Performance Optimization

1. **Image Optimization**:
   - Use multi-stage builds
   - Minimize layer count
   - Use appropriate base images

2. **Model Optimization**:
   - Use quantized models
   - Enable attention slicing
   - Configure memory offloading

3. **Scaling Configuration**:
   - Set appropriate concurrency limits
   - Configure auto-scaling parameters
   - Use traffic allocation for A/B testing

## Security Considerations

### Network Security

1. **VPC Configuration**:
   ```bash
   # Deploy to VPC (optional)
   gcloud run services update daylily-avatar \
     --region us-central1 \
     --vpc-connector your-vpc-connector
   ```

2. **Ingress Control**:
   ```bash
   # Restrict ingress
   gcloud run services update daylily-avatar \
     --region us-central1 \
     --ingress internal-and-cloud-load-balancing
   ```

### Authentication

1. **Remove public access**:
   ```bash
   gcloud run services remove-iam-policy-binding daylily-avatar \
     --region us-central1 \
     --member="allUsers" \
     --role="roles/run.invoker"
   ```

2. **Add authenticated access**:
   ```bash
   gcloud run services add-iam-policy-binding daylily-avatar \
     --region us-central1 \
     --member="user:your-email@domain.com" \
     --role="roles/run.invoker"
   ```

### Container Security

1. **Use non-root user** (already configured in Dockerfile)
2. **Scan for vulnerabilities**:
   ```bash
   gcloud container images scan gcr.io/your-project-id/daylily:latest
   ```

3. **Use Binary Authorization** (optional):
   ```bash
   gcloud container binauthz policy import policy.yaml
   ```

## Deployment Checklist

- [ ] Google Cloud project created and configured
- [ ] Required APIs enabled
- [ ] IAM permissions configured
- [ ] Container image built and pushed
- [ ] Service deployed to Cloud Run
- [ ] Health checks passing
- [ ] Environment variables configured
- [ ] Secrets management set up
- [ ] Monitoring and alerting configured
- [ ] Security policies applied
- [ ] Performance testing completed
- [ ] Documentation updated

## Support and Maintenance

### Regular Maintenance Tasks

1. **Update dependencies** monthly
2. **Review security patches** weekly
3. **Monitor resource usage** daily
4. **Check error rates** daily
5. **Update documentation** as needed

### Backup and Recovery

1. **Configuration backup**:
   ```bash
   gcloud run services describe daylily-avatar --region us-central1 --format export > backup.yaml
   ```

2. **Container image backup**:
   ```bash
   gcloud container images add-tag gcr.io/your-project-id/daylily:latest gcr.io/your-project-id/daylily:backup-$(date +%Y%m%d)
   ```

### Scaling for Production

For production workloads, consider:

1. **Multi-region deployment** for high availability
2. **Load balancing** across regions
3. **CDN integration** for static assets
4. **Database integration** for user management
5. **Monitoring and alerting** for 24/7 operations

---

For additional support, please refer to the [troubleshooting guide](TROUBLESHOOTING.md) or create an issue in the project repository.
