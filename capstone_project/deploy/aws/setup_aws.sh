#!/usr/bin/env bash
# One-shot provisioning with the AWS CLI: S3 bucket, SSM secret, IAM role, security group, EC2 instance.
#
#   export AWS_REGION=us-east-1
#   export S3_BUCKET=my-team-research-assistant-123     # globally unique
#   export KEY_NAME=my-ec2-keypair                      # existing EC2 key pair (for SSH)
#   export REPO_URL=https://github.com/<you>/ai-investment-research-assistant.git   # optional
#   export ANTHROPIC_API_KEY=...                        # stored in SSM, never on disk locally
#   bash deploy/aws/setup_aws.sh
set -euo pipefail

: "${AWS_REGION:?set AWS_REGION}"; : "${S3_BUCKET:?set S3_BUCKET}"; : "${KEY_NAME:?set KEY_NAME}"
REPO_URL="${REPO_URL:-}"
INSTANCE_TYPE="${INSTANCE_TYPE:-t3.small}"
NAME=research-assistant
HERE="$(cd "$(dirname "$0")" && pwd)"
export AWS_DEFAULT_REGION="$AWS_REGION"

echo "==> S3 bucket s3://$S3_BUCKET (private, encrypted)"
if ! aws s3api head-bucket --bucket "$S3_BUCKET" 2>/dev/null; then
  if [ "$AWS_REGION" = "us-east-1" ]; then
    aws s3api create-bucket --bucket "$S3_BUCKET"
  else
    aws s3api create-bucket --bucket "$S3_BUCKET" --create-bucket-configuration LocationConstraint="$AWS_REGION"
  fi
fi
aws s3api put-public-access-block --bucket "$S3_BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-encryption --bucket "$S3_BUCKET" --server-side-encryption-configuration \
  '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'

if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
  echo "==> Storing Claude API key in SSM Parameter Store (SecureString)"
  aws ssm put-parameter --name /research-assistant/anthropic-api-key --type SecureString \
    --value "$ANTHROPIC_API_KEY" --overwrite >/dev/null
else
  echo "!! ANTHROPIC_API_KEY not set: the app will run in offline mode until you add the SSM parameter."
fi

echo "==> IAM role + instance profile"
if ! aws iam get-role --role-name "$NAME-ec2" >/dev/null 2>&1; then
  aws iam create-role --role-name "$NAME-ec2" --assume-role-policy-document "file://$HERE/ec2_trust_policy.json" >/dev/null
fi
sed "s/REPLACE_BUCKET/$S3_BUCKET/g" "$HERE/iam_policy.json" > /tmp/$NAME-policy.json
aws iam put-role-policy --role-name "$NAME-ec2" --policy-name "$NAME-s3-ssm" --policy-document "file:///tmp/$NAME-policy.json"
if ! aws iam get-instance-profile --instance-profile-name "$NAME-profile" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$NAME-profile" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$NAME-profile" --role-name "$NAME-ec2"
  sleep 10  # IAM propagation
fi

echo "==> Security group (8501 + 22 from your IP only)"
MY_IP="$(curl -fs https://checkip.amazonaws.com)/32"
VPC_ID=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
SG_ID=$(aws ec2 describe-security-groups --filters Name=group-name,Values=$NAME-sg Name=vpc-id,Values=$VPC_ID \
        --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG_ID" = "None" ]; then
  SG_ID=$(aws ec2 create-security-group --group-name $NAME-sg --description "Research assistant" --vpc-id "$VPC_ID" --query GroupId --output text)
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" --protocol tcp --port 8501 --cidr "$MY_IP"
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" --protocol tcp --port 22 --cidr "$MY_IP"
fi

echo "==> Launching EC2 ($INSTANCE_TYPE, Amazon Linux 2023)"
AMI=$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
      --query Parameter.Value --output text)
sed -e "s|__REPO_URL__|$REPO_URL|" -e "s|__S3_BUCKET__|$S3_BUCKET|" -e "s|__AWS_REGION__|$AWS_REGION|" \
  "$HERE/user_data.sh" > /tmp/$NAME-user-data.sh
INSTANCE_ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" --key-name "$KEY_NAME" \
  --security-group-ids "$SG_ID" --iam-instance-profile Name=$NAME-profile \
  --metadata-options HttpTokens=required \
  --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=20,VolumeType=gp3,Encrypted=true}' \
  --user-data "file:///tmp/$NAME-user-data.sh" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
  --query 'Instances[0].InstanceId' --output text)
aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
IP=$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

echo
echo "Instance: $INSTANCE_ID  Public IP: $IP"
echo "App (ready in ~3-5 min): http://$IP:8501"
[ -z "$REPO_URL" ] && echo "No REPO_URL given — push the code with: bash deploy/aws/push_code.sh $IP ~/.ssh/$KEY_NAME.pem"
echo "Upload synthetic data to S3 from your machine: S3_BUCKET=$S3_BUCKET python scripts/generate_data.py --upload"
