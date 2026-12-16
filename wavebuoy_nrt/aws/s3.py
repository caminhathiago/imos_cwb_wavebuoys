"""Thin boto3 client for the AusWaves bucket (AUSWAVES_AWS_S3_* env variables).

All AWS access goes through boto3 -- never through drives mounted on the VM.
"""

from __future__ import annotations

import os

import boto3
from botocore.config import Config as Boto3Config
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()

_MISSING_CODES = {"NoSuchKey", "404", "NotFound"}
MAX_POOL_CONNECTIONS = 12  # >= 2 x ops.MAX_WORKERS


class AusWavesS3:

    def __init__(
        self,
        bucket: str | None = None,
        region_name: str | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        retries: int = 5,
        connect_timeout: int = 10,
        read_timeout: int = 60,
    ):
        self.bucket = bucket or os.getenv("AUSWAVES_AWS_S3_BUCKET")

        if not self.bucket:
            raise EnvironmentError("AUSWAVES_AWS_S3_BUCKET is not set (see .env)")

        config = Boto3Config(
            region_name=region_name or os.getenv("AUSWAVES_AWS_S3_REGION"),
            signature_version="v4",
            retries={"max_attempts": retries, "mode": "standard"},
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            # one client is shared by the site threads (core/ops.for_each_site); boto3's
            # default pool of 10 connections would make more workers queue
            max_pool_connections=MAX_POOL_CONNECTIONS,
        )
        session = boto3.Session(
            aws_access_key_id=aws_access_key_id
            or os.getenv("AUSWAVES_AWS_S3_ACCESS_KEY_ID"),
            aws_secret_access_key=aws_secret_access_key
            or os.getenv("AUSWAVES_AWS_S3_ACCESS_KEY_SECRET"),
        )
        self.client = session.client("s3", config=config)

    def get_bytes(self, key: str) -> bytes | None:
        """Object content, or None if the key does not exist. Other errors propagate."""

        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in _MISSING_CODES:
                return None

            raise

        return response["Body"].read()

    def put_bytes(self, key: str, data: bytes, content_type: str = "text/csv") -> None:
        self.client.put_object(
            Bucket=self.bucket, Key=key, Body=data, ContentType=content_type
        )

    def list_sizes(self, prefix: str) -> dict[str, int]:
        """{key: size in bytes} of every object under ``prefix`` (paginated)."""
        sizes: dict[str, int] = {}
        paginator = self.client.get_paginator("list_objects_v2")

        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            sizes.update({obj["Key"]: obj["Size"] for obj in page.get("Contents", [])})

        return sizes

    def list_keys(self, prefix: str) -> list[str]:
        """All keys under ``prefix`` (paginated), sorted."""
        keys: list[str] = []
        paginator = self.client.get_paginator("list_objects_v2")

        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            keys.extend(obj["Key"] for obj in page.get("Contents", []))

        return sorted(keys)
