#!/usr/bin/env bash
# Copy the project to an EC2 instance (when not using a Git repo) and (re)start the container.
#   S3_BUCKET=my-bucket bash deploy/aws/push_code.sh <public-ip> <path-to-key.pem>
set -euo pipefail
IP="$1"; KEY="$2"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
APP_DIR=/opt/research-assistant

tar -C "$ROOT" --exclude=.venv --exclude=.git --exclude=.env --exclude=outputs --exclude='data/raw' \
    --exclude='data/index' --exclude='__pycache__' -czf /tmp/research-assistant.tgz .
scp -i "$KEY" -o StrictHostKeyChecking=accept-new /tmp/research-assistant.tgz ec2-user@"$IP":/tmp/
ssh -i "$KEY" ec2-user@"$IP" "sudo S3_BUCKET='${S3_BUCKET:-}' bash -s" <<'REMOTE'
set -euo pipefail
APP_DIR=/opt/research-assistant
mkdir -p "$APP_DIR" && tar -xzf /tmp/research-assistant.tgz -C "$APP_DIR"
cd "$APP_DIR"
TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
if [ ! -f .env ]; then
  API_KEY=$(aws ssm get-parameter --region "$REGION" --name /research-assistant/anthropic-api-key \
            --with-decryption --query Parameter.Value --output text 2>/dev/null || true)
  umask 077
  printf 'LLM_MODE=auto\nCLAUDE_MODEL=claude-opus-5-5\nANTHROPIC_API_KEY=%s\nS3_BUCKET=%s\nS3_PREFIX=research-assistant\nAWS_REGION=%s\n' \
    "$API_KEY" "${S3_BUCKET:-}" "$REGION" > .env
  echo "Wrote .env — set S3_BUCKET in $APP_DIR/.env if it is empty, then re-run this script."
fi
mkdir -p data outputs && chown -R 1000:1000 data outputs
docker build -t research-assistant:latest .
docker rm -f research-assistant 2>/dev/null || true
docker run -d --name research-assistant --restart unless-stopped -p 8501:8501 --env-file .env \
  -v "$APP_DIR/data:/app/data" -v "$APP_DIR/outputs:/app/outputs" research-assistant:latest
docker ps --filter name=research-assistant
REMOTE
echo "Open http://$IP:8501"
