#!/bin/bash
# EC2 user-data for Amazon Linux 2023. setup_aws.sh fills in the __PLACEHOLDERS__.
# Installs Docker, fetches the code, reads the Claude API key from SSM and starts the container.
set -euxo pipefail

REPO_URL="__REPO_URL__"
S3_BUCKET="__S3_BUCKET__"
AWS_REGION="__AWS_REGION__"
SSM_PARAM="/research-assistant/anthropic-api-key"

dnf update -y
dnf install -y docker git
systemctl enable --now docker
usermod -aG docker ec2-user

APP_DIR=/opt/research-assistant
if [ -n "$REPO_URL" ] && [ "$REPO_URL" != "__REPO_URL__" ]; then
  git clone "$REPO_URL" "$APP_DIR"
else
  # No repo given: the code is copied in later with deploy/aws/push_code.sh, which re-runs the steps below.
  mkdir -p "$APP_DIR"; exit 0
fi

cd "$APP_DIR"
API_KEY=$(aws ssm get-parameter --region "$AWS_REGION" --name "$SSM_PARAM" --with-decryption \
          --query Parameter.Value --output text 2>/dev/null || true)

umask 077
cat > .env <<ENV
LLM_MODE=auto
CLAUDE_MODEL=claude-opus-5-5
ANTHROPIC_API_KEY=${API_KEY}
S3_BUCKET=${S3_BUCKET}
S3_PREFIX=research-assistant
AWS_REGION=${AWS_REGION}
ENV

docker build -t research-assistant:latest .
docker rm -f research-assistant 2>/dev/null || true
docker run -d --name research-assistant --restart unless-stopped -p 8501:8501 --env-file .env \
  -v "$APP_DIR/data:/app/data" -v "$APP_DIR/outputs:/app/outputs" research-assistant:latest
chown -R 1000:1000 "$APP_DIR/data" "$APP_DIR/outputs" 2>/dev/null || true
