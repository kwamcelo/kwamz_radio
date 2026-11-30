from typing import Any

import pytest
from botocore.exceptions import ClientError

from kwamz_pipeline.imports import __main__ as cli
from kwamz_pipeline.imports.job import UPLOAD_EXPIRY_RULE, expire_uploads
from kwamz_pipeline.r2 import R2Uploader

OTHER_RULE = {
    "ID": "owner-rule",
    "Status": "Enabled",
    "Filter": {"Prefix": "tmp/"},
    "Expiration": {"Days": 1},
}


class FakeS3:
    """The bucket-lifecycle calls of a boto3 S3 client (no network)."""

    def __init__(self, rules: list[dict[str, Any]] | None = None) -> None:
        self.rules = rules
        self.puts = 0

    def get_bucket_lifecycle_configuration(self, Bucket: str) -> dict[str, Any]:  # noqa: N803
        assert Bucket == "bucket"
        if self.rules is None:
            error = {"Error": {"Code": "NoSuchLifecycleConfiguration", "Message": "none"}}
            raise ClientError(error, "GetBucketLifecycleConfiguration")  # pyright: ignore[reportArgumentType]
        return {"Rules": [dict(r) for r in self.rules]}

    def put_bucket_lifecycle_configuration(
        self,
        Bucket: str,  # noqa: N803
        LifecycleConfiguration: dict[str, Any],  # noqa: N803
    ) -> None:
        self.puts += 1
        self.rules = LifecycleConfiguration["Rules"]


def test_adds_the_rule_to_a_bucket_without_one_and_is_idempotent() -> None:
    s3 = FakeS3()
    bucket = R2Uploader(s3, "bucket")
    assert expire_uploads(bucket) is True
    assert s3.rules == [
        {
            "ID": UPLOAD_EXPIRY_RULE,
            "Status": "Enabled",
            "Filter": {"Prefix": "exports/uploads/"},
            "Expiration": {"Days": 30},
        }
    ]
    assert expire_uploads(bucket) is False
    assert s3.puts == 1


def test_keeps_other_rules_and_replaces_an_outdated_one() -> None:
    old = {
        "ID": UPLOAD_EXPIRY_RULE,
        "Status": "Enabled",
        "Filter": {"Prefix": "exports/uploads/"},
        "Expiration": {"Days": 7},
    }
    s3 = FakeS3([OTHER_RULE, old])
    assert expire_uploads(R2Uploader(s3, "bucket")) is True
    assert s3.rules is not None
    assert s3.rules[0] == OTHER_RULE
    assert [r["Expiration"]["Days"] for r in s3.rules] == [1, 30]


def test_rule_never_matches_plays_or_sessions() -> None:
    s3 = FakeS3()
    expire_uploads(R2Uploader(s3, "bucket"))
    assert s3.rules is not None
    [rule] = s3.rules
    prefix = rule["Filter"]["Prefix"]
    for kept in ("exports/plays/abc/1.parquet", "exports/sessions/abc/report.json"):
        assert not kept.startswith(prefix)
    assert "exports/uploads/1.zip".startswith(prefix)


def test_other_errors_are_raised() -> None:
    class Denied(FakeS3):
        def get_bucket_lifecycle_configuration(self, Bucket: str) -> dict[str, Any]:  # noqa: N803
            error = {"Error": {"Code": "AccessDenied", "Message": "no"}}
            raise ClientError(error, "GetBucketLifecycleConfiguration")  # pyright: ignore[reportArgumentType]

    with pytest.raises(ClientError):
        expire_uploads(R2Uploader(Denied(), "bucket"))


def test_cli_command(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    s3 = FakeS3()
    monkeypatch.setattr(
        cli.R2Uploader, "from_env", classmethod(lambda _cls: R2Uploader(s3, "bucket"))
    )
    cli.main(["expire-uploads"])
    assert "expires after 30 days" in capsys.readouterr().out
    assert s3.puts == 1
