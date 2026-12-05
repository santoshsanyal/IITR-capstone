# Deploying on AWS (EC2 + S3 + Docker)

```
 Browser ──HTTP 8501──► EC2 (Amazon Linux 2023, Docker)
                          └─ container: Streamlit + agents
                               ├─ IAM instance role ──► S3  s3://<bucket>/research-assistant/{raw,briefs}/
                               └─ startup reads ──────► SSM Parameter Store /research-assistant/anthropic-api-key
                               └─ HTTPS ──────────────► Claude API
```

| Component | AWS service | Notes |
|---|---|---|
| Application hosting | **EC2** `t3.small` (2 GB RAM is enough; TF-IDF index is in memory) | IMDSv2 required, encrypted gp3 root volume |
| File storage | **S3** | `raw/` = reports, news, uploads; `briefs/` = approved briefs. Public access blocked, SSE-S3 |
| Containerization | **Docker** | `Dockerfile` in repo root, health check on `/_stcore/health` |
| Secrets | SSM Parameter Store (SecureString) | Never bake the API key into the image or the repo |
| Permissions | IAM role + instance profile | Least privilege: object R/W on one prefix, list on that prefix, read one SSM parameter |

## Option A — scripted (AWS CLI)

Prerequisites: AWS CLI v2 configured (`aws configure` or SSO), an EC2 key pair.

```bash
export AWS_REGION=us-east-1
export S3_BUCKET=<team>-research-assistant-<random>
export KEY_NAME=<your-keypair>
export REPO_URL=https://github.com/<you>/ai-investment-research-assistant.git   # optional
export ANTHROPIC_API_KEY=<your key>
bash deploy/aws/setup_aws.sh
```

Without `REPO_URL`, push the code after the instance is up:

```bash
S3_BUCKET=$S3_BUCKET bash deploy/aws/push_code.sh <public-ip> ~/.ssh/<your-keypair>.pem
```

Seed S3 with synthetic data from your laptop (the container downloads `raw/` from S3 on first start, or generates data itself if S3 is empty):

```bash
S3_BUCKET=$S3_BUCKET python scripts/generate_data.py --upload
```

## Option B — console (step by step, for learners)

1. **S3** → Create bucket → keep *Block all public access* on → default encryption SSE-S3.
2. **Systems Manager → Parameter Store** → Create `/research-assistant/anthropic-api-key`, type *SecureString*.
3. **IAM → Roles** → Create role → trusted entity *EC2* → add inline policy from `iam_policy.json` (replace `REPLACE_BUCKET`).
4. **EC2 → Launch instance** → Amazon Linux 2023, `t3.small`, your key pair, new security group with inbound **TCP 8501** and **TCP 22** from *My IP* only → *Advanced details*: IAM instance profile = the role, *User data* = contents of `user_data.sh` with the three placeholders replaced.
5. Wait ~5 minutes, open `http://<public-ip>:8501`.

## Operating

```bash
ssh -i key.pem ec2-user@<ip>
docker logs -f research-assistant          # app logs
docker restart research-assistant          # restart
aws s3 ls s3://$S3_BUCKET/research-assistant/briefs/   # approved briefs
```

Update the code: `git pull && docker build -t research-assistant . && docker rm -f research-assistant && docker run ...` (or re-run `push_code.sh`).

## Hardening (stretch goals)

- Put nginx or an Application Load Balancer with an ACM certificate in front for HTTPS, close 8501 to the world.
- Add authentication (Cognito on the ALB, or Streamlit auth).
- Ship logs to CloudWatch (`--log-driver awslogs`).
- Build in CI and push to ECR instead of building on the instance.

## Clean-up (avoid charges)

```bash
aws ec2 terminate-instances --instance-ids <id>
aws s3 rb s3://$S3_BUCKET --force
aws ssm delete-parameter --name /research-assistant/anthropic-api-key
aws iam remove-role-from-instance-profile --instance-profile-name research-assistant-profile --role-name research-assistant-ec2
aws iam delete-instance-profile --instance-profile-name research-assistant-profile
aws iam delete-role-policy --role-name research-assistant-ec2 --policy-name research-assistant-s3-ssm
aws iam delete-role --role-name research-assistant-ec2
aws ec2 delete-security-group --group-name research-assistant-sg
```
