"""File storage: Amazon S3 when S3_BUCKET is set (credentials from the EC2 IAM role), else local disk.

Every S3 call is retried with exponential back-off (3 attempts). If saving a brief to S3 still fails,
the brief is written to local disk instead so an approved brief is never lost.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from .config import settings
from .resilience import events, retry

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
            try:
                self._put(key, markdown.encode("utf-8"), "text/markdown")
                return f"s3://{self.bucket}/{key}"
            except Exception as e:
                events.add(f"Storage: S3 upload failed after retries ({e.__class__.__name__}) — saved locally instead.")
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
            try:
                self._put(self._key("raw", "uploads", safe), data)
            except Exception as e:
                events.add(f"Storage: could not mirror {safe} to S3 ({e.__class__.__name__}); kept locally.")
        return local

    @retry(attempts=3, base_delay=0.5)
    def _put(self, key: str, body: bytes, content_type: str = "application/octet-stream") -> None:
        self._s3.put_object(Bucket=self.bucket, Key=key, Body=body, ContentType=content_type,
                            ServerSideEncryption="AES256")

    def sync_raw_to_s3(self) -> int:
        """Upload every file under data/raw to s3://bucket/prefix/raw/ (used after data generation)."""
        if not self._s3:
            return 0
        n = 0
        for p in settings.raw_dir.rglob("*"):
            if p.is_file():
                retry(attempts=3)(self._s3.upload_file)(
                    str(p), self.bucket, self._key("raw", str(p.relative_to(settings.raw_dir))),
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
                retry(attempts=3)(self._s3.download_file)(self.bucket, obj["Key"], str(dest))
                n += 1
        return n

    def list_briefs(self) -> List[str]:
        if self._s3:
            resp = self._s3.list_objects_v2(Bucket=self.bucket, Prefix=self._key("briefs") + "/")
            return sorted((o["Key"] for o in resp.get("Contents", [])), reverse=True)
        return sorted((p.name for p in settings.output_dir.glob("brief_*.md")), reverse=True)
