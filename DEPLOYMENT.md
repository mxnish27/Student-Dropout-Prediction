# 🚀 Deployment Guide - Student Dropout Prediction System

This guide covers deploying the Student Dropout Prediction System to AWS Lambda with API Gateway.

## Table of Contents

1. [Deployment Options](#deployment-options)
2. [Local Deployment](#local-deployment)
3. [Docker Deployment](#docker-deployment)
4. [AWS Lambda Deployment](#aws-lambda-deployment)
5. [Production Considerations](#production-considerations)
6. [Monitoring & Maintenance](#monitoring--maintenance)

## Deployment Options

### Option 1: Local Development
- **Use Case**: Development and testing
- **Cost**: Free
- **Scalability**: Limited
- **Setup Time**: 5 minutes

### Option 2: Docker Container
- **Use Case**: On-premise or cloud VMs
- **Cost**: Infrastructure costs
- **Scalability**: Manual scaling
- **Setup Time**: 15 minutes

### Option 3: AWS Lambda + API Gateway
- **Use Case**: Production serverless deployment
- **Cost**: Pay-per-request
- **Scalability**: Auto-scaling
- **Setup Time**: 30 minutes

## Local Deployment

### Quick Start

```bash
# Activate virtual environment
source venv/bin/activate  # Windows: venv\Scripts\activate

# Start the API
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Access at http://localhost:8000
```

### Production Mode

```bash
# Install production server
pip install gunicorn

# Run with Gunicorn (Linux/Mac)
gunicorn api.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000

# Windows: Use uvicorn with multiple workers
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Configuration

Create `.env` file:

```bash
# .env
MODEL_PATH=models/best_model.pkl
PREPROCESSOR_PATH=models/preprocessor.pkl
LOG_LEVEL=INFO
```

## Docker Deployment

### Step 1: Build Docker Image

```bash
# Build the image
docker build -t student-dropout-api:latest .

# Verify image
docker images | grep student-dropout-api
```

### Step 2: Run Container

```bash
# Run container
docker run -d \
  --name student-dropout-api \
  -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  student-dropout-api:latest

# Check logs
docker logs -f student-dropout-api

# Test API
curl http://localhost:8000/health
```

### Step 3: Docker Compose (Recommended)

```bash
# Start all services
docker-compose up -d

# Services:
# - API: http://localhost:8000
# - MLflow: http://localhost:5000

# View logs
docker-compose logs -f api

# Stop services
docker-compose down
```

### Step 4: Push to Registry (Optional)

```bash
# Tag image
docker tag student-dropout-api:latest your-registry/student-dropout-api:latest

# Push to Docker Hub
docker push your-registry/student-dropout-api:latest

# Or push to AWS ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin your-account.dkr.ecr.us-east-1.amazonaws.com
docker tag student-dropout-api:latest your-account.dkr.ecr.us-east-1.amazonaws.com/student-dropout-api:latest
docker push your-account.dkr.ecr.us-east-1.amazonaws.com/student-dropout-api:latest
```

## AWS Lambda Deployment

### Prerequisites

1. **AWS Account**: Active AWS account
2. **AWS CLI**: Installed and configured
3. **IAM Permissions**: Lambda, API Gateway, S3, CloudFormation

### Step 1: Configure AWS CLI

```bash
# Install AWS CLI
pip install awscli

# Configure credentials
aws configure
# AWS Access Key ID: YOUR_ACCESS_KEY
# AWS Secret Access Key: YOUR_SECRET_KEY
# Default region: us-east-1
# Default output format: json

# Verify configuration
aws sts get-caller-identity
```

### Step 2: Prepare Deployment Package

The model files are too large for direct Lambda upload. Use S3:

```bash
# Create S3 bucket for models
aws s3 mb s3://student-dropout-models-YOUR_ACCOUNT_ID

# Upload model files
aws s3 cp models/best_model.pkl s3://student-dropout-models-YOUR_ACCOUNT_ID/models/
aws s3 cp models/preprocessor.pkl s3://student-dropout-models-YOUR_ACCOUNT_ID/models/

# Verify upload
aws s3 ls s3://student-dropout-models-YOUR_ACCOUNT_ID/models/
```

### Step 3: Deploy with CloudFormation

```bash
# Update the CloudFormation template with your account ID
# Edit aws/cloudformation_template.yaml

# Deploy stack
aws cloudformation create-stack \
  --stack-name student-dropout-prediction \
  --template-body file://aws/cloudformation_template.yaml \
  --capabilities CAPABILITY_IAM

# Check deployment status
aws cloudformation describe-stacks \
  --stack-name student-dropout-prediction \
  --query 'Stacks[0].StackStatus'

# Wait for completion (5-10 minutes)
aws cloudformation wait stack-create-complete \
  --stack-name student-dropout-prediction
```

### Step 4: Get API Endpoint

```bash
# Get API Gateway URL
aws cloudformation describe-stacks \
  --stack-name student-dropout-prediction \
  --query 'Stacks[0].Outputs[?OutputKey==`ApiEndpoint`].OutputValue' \
  --output text

# Example output:
# https://abc123xyz.execute-api.us-east-1.amazonaws.com/prod
```

### Step 5: Test Lambda Deployment

```bash
# Set API endpoint
API_ENDPOINT="https://your-api-id.execute-api.us-east-1.amazonaws.com/prod"

# Health check
curl $API_ENDPOINT/health

# Make prediction
curl -X POST $API_ENDPOINT/predict \
  -H "Content-Type: application/json" \
  -d '{
    "marital_status": 1,
    "application_mode": 8,
    "course": 33,
    "age_at_enrollment": 20,
    "curricular_units_1st_sem_approved": 5,
    "curricular_units_1st_sem_grade": 13.5,
    "curricular_units_2nd_sem_approved": 5,
    "curricular_units_2nd_sem_grade": 13.2,
    "unemployment_rate": 10.8,
    "inflation_rate": 1.4,
    "gdp": 1.74
  }'
```

### Step 6: Update Lambda Function

When you update the model:

```bash
# Upload new model to S3
aws s3 cp models/best_model.pkl s3://student-dropout-models-YOUR_ACCOUNT_ID/models/

# Update Lambda function code
python aws/lambda_deployment.py

# Or update via AWS CLI
zip -r lambda_deployment.zip api/ src/ models/ config/
aws lambda update-function-code \
  --function-name student-dropout-prediction \
  --zip-file fileb://lambda_deployment.zip
```

### Alternative: Manual Lambda Setup

If CloudFormation fails, deploy manually:

#### 1. Create IAM Role

```bash
# Create role
aws iam create-role \
  --role-name lambda-student-dropout-role \
  --assume-role-policy-document '{
    "Version": "2012-10-17",
    "Statement": [{
      "Effect": "Allow",
      "Principal": {"Service": "lambda.amazonaws.com"},
      "Action": "sts:AssumeRole"
    }]
  }'

# Attach policies
aws iam attach-role-policy \
  --role-name lambda-student-dropout-role \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
```

#### 2. Create Lambda Function

```bash
# Package code
zip -r lambda_deployment.zip api/ src/ config/

# Create function
aws lambda create-function \
  --function-name student-dropout-prediction \
  --runtime python3.10 \
  --role arn:aws:iam::YOUR_ACCOUNT_ID:role/lambda-student-dropout-role \
  --handler api.lambda_handler.handler \
  --zip-file fileb://lambda_deployment.zip \
  --timeout 30 \
  --memory-size 512 \
  --environment Variables={MODEL_BUCKET=student-dropout-models-YOUR_ACCOUNT_ID}
```

#### 3. Create API Gateway

```bash
# Create REST API
aws apigatewayv2 create-api \
  --name student-dropout-api \
  --protocol-type HTTP \
  --target arn:aws:lambda:us-east-1:YOUR_ACCOUNT_ID:function:student-dropout-prediction

# Grant API Gateway permission to invoke Lambda
aws lambda add-permission \
  --function-name student-dropout-prediction \
  --statement-id apigateway-invoke \
  --action lambda:InvokeFunction \
  --principal apigateway.amazonaws.com
```

## Production Considerations

### Security

#### 1. API Authentication

Add API key authentication:

```python
# api/main.py
from fastapi import Security, HTTPException
from fastapi.security import APIKeyHeader

API_KEY_HEADER = APIKeyHeader(name="X-API-Key")

@app.post("/predict")
async def predict(student: StudentData, api_key: str = Security(API_KEY_HEADER)):
    if api_key != os.getenv("API_KEY"):
        raise HTTPException(status_code=403, detail="Invalid API key")
    # ... rest of the code
```

#### 2. HTTPS Only

```python
# Force HTTPS in production
from fastapi.middleware.httpsredirect import HTTPSRedirectMiddleware

if os.getenv("ENVIRONMENT") == "production":
    app.add_middleware(HTTPSRedirectMiddleware)
```

#### 3. Rate Limiting

```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/predict")
@limiter.limit("100/minute")
async def predict(request: Request, student: StudentData):
    # ... prediction code
```

### Performance Optimization

#### 1. Model Caching

Models are loaded once at startup and cached in memory.

#### 2. Batch Processing

Use `/predict/batch` endpoint for multiple predictions:

```python
# More efficient than multiple single predictions
students = [student1, student2, student3]
response = requests.post(f"{API_URL}/predict/batch", json=students)
```

#### 3. Lambda Configuration

Optimize Lambda settings:

```bash
# Increase memory for faster execution
aws lambda update-function-configuration \
  --function-name student-dropout-prediction \
  --memory-size 1024 \
  --timeout 60
```

### Monitoring

#### 1. CloudWatch Logs

```bash
# View Lambda logs
aws logs tail /aws/lambda/student-dropout-prediction --follow

# Filter errors
aws logs filter-log-events \
  --log-group-name /aws/lambda/student-dropout-prediction \
  --filter-pattern "ERROR"
```

#### 2. CloudWatch Metrics

Monitor in AWS Console:
- Invocations
- Duration
- Errors
- Throttles

#### 3. Custom Metrics

Add logging to track predictions:

```python
import logging

logger = logging.getLogger(__name__)

@app.post("/predict")
async def predict(student: StudentData):
    result = # ... prediction
    logger.info(f"Prediction: {result.prediction}, Probability: {result.probability}")
    return result
```

### Cost Optimization

#### Lambda Pricing

- **Requests**: $0.20 per 1M requests
- **Duration**: $0.0000166667 per GB-second

**Example Monthly Cost:**
- 1M requests/month
- 512MB memory, 1s average duration
- Cost: ~$10/month

#### Optimization Tips

1. **Use appropriate memory**: Don't over-provision
2. **Optimize cold starts**: Keep functions warm
3. **Use S3 for models**: Cheaper than Lambda storage
4. **Enable caching**: Cache frequent predictions

### Scaling

#### Auto-scaling (Lambda)

Lambda auto-scales automatically. Configure:

```bash
# Set concurrency limits
aws lambda put-function-concurrency \
  --function-name student-dropout-prediction \
  --reserved-concurrent-executions 100
```

#### Load Testing

```bash
# Install load testing tool
pip install locust

# Run load test
locust -f tests/load_test.py --host=https://your-api.com
```

## Monitoring & Maintenance

### Health Checks

```bash
# Automated health check script
#!/bin/bash
API_URL="https://your-api.com"

response=$(curl -s -o /dev/null -w "%{http_code}" $API_URL/health)

if [ $response -eq 200 ]; then
    echo "API is healthy"
else
    echo "API is down! Status: $response"
    # Send alert
fi
```

### Model Updates

```bash
# 1. Train new model
python scripts/train_pipeline.py

# 2. Upload to S3
aws s3 cp models/best_model.pkl s3://your-bucket/models/

# 3. Update Lambda
python aws/lambda_deployment.py

# 4. Test
curl https://your-api.com/health
```

### Rollback

```bash
# List function versions
aws lambda list-versions-by-function \
  --function-name student-dropout-prediction

# Rollback to previous version
aws lambda update-alias \
  --function-name student-dropout-prediction \
  --name prod \
  --function-version 2
```

### Backup

```bash
# Backup models
aws s3 sync models/ s3://your-backup-bucket/models-$(date +%Y%m%d)/

# Backup code
git tag -a v1.0.0 -m "Production release"
git push origin v1.0.0
```

## Troubleshooting

### Lambda Timeout

**Issue**: Function times out

**Solution**:
```bash
aws lambda update-function-configuration \
  --function-name student-dropout-prediction \
  --timeout 60
```

### Out of Memory

**Issue**: Lambda runs out of memory

**Solution**:
```bash
aws lambda update-function-configuration \
  --function-name student-dropout-prediction \
  --memory-size 1024
```

### Cold Start Issues

**Issue**: Slow first request

**Solution**: Use Lambda warming:
```bash
# Create CloudWatch rule to ping every 5 minutes
aws events put-rule \
  --name warm-lambda \
  --schedule-expression "rate(5 minutes)"
```

## Next Steps

1. **Set up CI/CD**: Automate deployments with GitHub Actions
2. **Add monitoring**: Implement comprehensive logging and alerting
3. **Enable caching**: Add Redis for prediction caching
4. **A/B testing**: Deploy multiple model versions
5. **Custom domain**: Set up custom domain with Route 53

## Support

For deployment issues:
- AWS Documentation: https://docs.aws.amazon.com/lambda/
- GitHub Issues: [Your Repository]
- Email: your.email@example.com

---

**Your API is now deployed and ready for production use! 🚀**
