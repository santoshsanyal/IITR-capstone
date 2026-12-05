"""File storage: Amazon S3 when S3_BUCKET is set (credentials from the EC2 IAM role), else local disk."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from .config import settings

log = logging.getLogger(__name__)


def _slug(text: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:n] or "brief"


class Storage:
    def __init__(self, bucket: Optional[str] = None, prefix: Optional[str] = None):
        self.bucket = bucket if bucket is not None else settings.s3_bucket
        self.prefix = prefix if prefix is not None else settings.s3_prefix
        self._s3 = None
        if self.bucket:
            import boto3

            self._s3 = boto3.client("s3", region_name=settings.aws_region)

    @property
    def backend(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}" if self._s3 else f"local: {settings.output_dir}"

    def _key(self, *parts: str) -> str:
        return "/".join(p.strip("/") for p in (self.prefix, *parts) if p)

    def save_brief(self, markdown: str, query: str) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        name = f"brief_{ts}_{_slug(query)}.md"
        if self._s3:
            key = self._key("briefs", name)
            self._s3.put_object(Bucket=self.bucket, Key=key, Body=markdown.encode("utf-8"),
                                ContentType="text/markdown", ServerSideEncryption="AES256")
            return f"s3://{self.bucket}/{key}"
        path = settings.output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
        return str(path)

    def save_upload(self, filename: str, data: bytes) -> Path:
        """Keep a local copy for indexing; mirror to S3 raw/uploads/ when configured."""
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)
        local = settings.raw_dir / "uploads" / safe
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
        if self._s3:
            self._s3.put_object(Bucket=self.bucket, Key=self._key("raw", "uploads", safe), Body=data,
                                ServerSideEncryption="AES256")
        return local

    def sync_raw_to_s3(self) -> int:
        """Upload every file under data/raw to s3://bucket/prefix/raw/ (used after data generation)."""
        if not self._s3:
            return 0
        n = 0
        for p in settings.raw_dir.rglob("*"):
            if p.is_file():
                self._s3.upload_file(str(p), self.bucket, self._key("raw", str(p.relative_to(settings.raw_dir))),
                                     ExtraArgs={"ServerSideEncryption": "AES256"})
                n += 1
        return n

    def sync_raw_from_s3(self) -> int:
        """Download s3://bucket/prefix/raw/ into data/raw (used on a fresh EC2 container)."""
        if not self._s3:
            return 0
        n = 0
        paginator = self._s3.get_paginator("list_objects_v2")
        root = self._key("raw") + "/"
        for page in paginator.paginate(Bucket=self.bucket, Prefix=root):
            for obj in page.get("Contents", []):
                rel = obj["Key"][len(root):]
                if not rel or rel.endswith("/"):
                    continue
                dest = settings.raw_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                self._s3.download_file(self.bucket, obj["Key"], str(dest))
                n += 1
        return n

    def list_briefs(self) -> List[str]:
        if self._s3:
            resp = self._s3.list_objects_v2(Bucket=self.bucket, Prefix=self._key("briefs") + "/")
            return sorted((o["Key"] for o in resp.get("Contents", [])), reverse=True)
        return sorted((p.name for p in settings.output_dir.glob("brief_*.md")), reverse=True)
