import boto3
import zipfile
import os
from pathlib import Path
import json

def create_lambda_package():
    """Create deployment package for AWS Lambda"""
    
    print("Creating Lambda deployment package...")
    
    package_dir = Path("lambda_package")
    package_dir.mkdir(exist_ok=True)
    
    files_to_include = [
        "api/main.py",
        "api/lambda_handler.py",
        "api/__init__.py",
        "src/",
        "models/",
        "config/"
    ]
    
    zip_path = "lambda_deployment.zip"
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for item in files_to_include:
            item_path = Path(item)
            if item_path.is_file():
                zipf.write(item_path, item_path.name)
            elif item_path.is_dir():
                for file in item_path.rglob('*'):
                    if file.is_file():
                        zipf.write(file, file.relative_to(item_path.parent))
    
    print(f"Deployment package created: {zip_path}")
    return zip_path


def deploy_to_lambda(function_name: str, role_arn: str, region: str = "us-east-1"):
    """Deploy to AWS Lambda"""
    
    zip_path = create_lambda_package()
    
    lambda_client = boto3.client('lambda', region_name=region)
    
    with open(zip_path, 'rb') as f:
        zip_content = f.read()
    
    try:
        response = lambda_client.create_function(
            FunctionName=function_name,
            Runtime='python3.10',
            Role=role_arn,
            Handler='api.lambda_handler.handler',
            Code={'ZipFile': zip_content},
            Timeout=30,
            MemorySize=512,
            Environment={
                'Variables': {
                    'MODEL_PATH': '/var/task/models/best_model.pkl',
                    'PREPROCESSOR_PATH': '/var/task/models/preprocessor.pkl'
                }
            }
        )
        
        print(f"Lambda function created: {response['FunctionArn']}")
        
    except lambda_client.exceptions.ResourceConflictException:
        print(f"Function {function_name} already exists. Updating...")
        
        response = lambda_client.update_function_code(
            FunctionName=function_name,
            ZipFile=zip_content
        )
        
        print(f"Lambda function updated: {response['FunctionArn']}")
    
    return response


if __name__ == "__main__":
    FUNCTION_NAME = "student-dropout-prediction"
    ROLE_ARN = "arn:aws:iam::YOUR_ACCOUNT_ID:role/lambda-execution-role"
    
    deploy_to_lambda(FUNCTION_NAME, ROLE_ARN)
