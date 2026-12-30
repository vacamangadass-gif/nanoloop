"""
CPU unit tests for `scripts/download_weights.py`:
  - `--dry-run` output & variant asset selection
  - Exact layout paths (`base_checkpoints/gpt2_loop_d1024/`, `chatsft_checkpoints/gpt2_loop_d1024/`, `tokenizer/`)
  - `$NANOCHAT_BASE_DIR` vs `~/.cache/nanochat` default resolution
  - SHA256 verification (matching, mismatch rejection, cached valid reuse, `--skip-verify`)

Run:
    CUDA_VISIBLE_DEVICES="" pytest -v tests/test_download_weights.py
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from unittest import mock

import pytest

from scripts import download_weights


class _FakeHTTPResponse:
    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_verified_sha256_embedded_for_all_assets():
    expected_assets = {asset.filename for asset in download_weights.RELEASE_ASSETS}
    assert set(download_weights.VERIFIED_SHA256.keys()) == expected_assets
    for fname, digest in download_weights.VERIFIED_SHA256.items():
        assert len(digest) == 64, f"Invalid digest length for {fname}: {digest}"
        assert all(c in "0123456789abcdef" for c in digest), f"Non-hex digest for {fname}: {digest}"


def test_resolve_default_out_dir(monkeypatch):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", "/tmp/custom_nanochat_dir")
    assert download_weights.resolve_default_out_dir() == Path("/tmp/custom_nanochat_dir")

    monkeypatch.delenv("NANOCHAT_BASE_DIR", raising=False)
    assert download_weights.resolve_default_out_dir() == Path.home() / ".cache" / "nanochat"


@pytest.mark.parametrize(
    ("variant", "expected_rel_paths"),
    [
        (
            "all",
            [
                "base_checkpoints/gpt2_loop_d1024/model_022888.pt",
                "base_checkpoints/gpt2_loop_d1024/meta_022888.json",
                "chatsft_checkpoints/gpt2_loop_d1024/model_000934.pt",
                "chatsft_checkpoints/gpt2_loop_d1024/meta_000934.json",
                "tokenizer/tokenizer.pkl",
                "tokenizer/token_bytes.pt",
            ],
        ),
        (
            "base",
            [
                "base_checkpoints/gpt2_loop_d1024/model_022888.pt",
                "base_checkpoints/gpt2_loop_d1024/meta_022888.json",
                "tokenizer/tokenizer.pkl",
                "tokenizer/token_bytes.pt",
            ],
        ),
        (
            "sft",
            [
                "chatsft_checkpoints/gpt2_loop_d1024/model_000934.pt",
                "chatsft_checkpoints/gpt2_loop_d1024/meta_000934.json",
                "tokenizer/tokenizer.pkl",
                "tokenizer/token_bytes.pt",
            ],
        ),
    ],
)
def test_plan_downloads_layout_paths(tmp_path, variant, expected_rel_paths):
    items = download_weights.plan_downloads(
        variant=variant,
        out_dir=tmp_path,
        repo="vacamangadass-gif/nanoloop",
        tag="v1.0.0",
    )
    assert [str(item.dest.relative_to(tmp_path)) for item in items] == expected_rel_paths
    for item in items:
        assert item.url == f"https://github.com/vacamangadass-gif/nanoloop/releases/download/v1.0.0/{item.filename}"


def test_dry_run_prints_plan_without_network(tmp_path, capsys, monkeypatch):
    def fail_urlopen(*args, **kwargs):
        raise AssertionError("urlopen must not be called during --dry-run")

    monkeypatch.setattr(download_weights.urllib.request, "urlopen", fail_urlopen)
    rc = download_weights.main(
        [
            "--variant",
            "all",
            "--out-dir",
            str(tmp_path),
            "--tag",
            "v1.0.0",
            "--repo",
            "vacamangadass-gif/nanoloop",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Dry run" in out
    assert "base_checkpoints/gpt2_loop_d1024/model_022888.pt" in out
    assert "chatsft_checkpoints/gpt2_loop_d1024/model_000934.pt" in out
    assert "tokenizer/tokenizer.pkl" in out
    assert not any(tmp_path.iterdir())


def test_parse_sha256sums_and_verify_file(tmp_path):
    digest_a = "a" * 64
    digest_b = "b" * 64
    parsed = download_weights.parse_sha256sums(
        f"# comment\n{digest_a}  model_022888.pt\n{digest_b} *subdir/tokenizer.pkl\n"
    )
    assert parsed == {"model_022888.pt": digest_a, "tokenizer.pkl": digest_b}

    sample = tmp_path / "sample.bin"
    payload = b"nanoloop-weights-payload"
    sample.write_bytes(payload)
    good_sha = hashlib.sha256(payload).hexdigest()

    assert download_weights.verify_file_sha256(sample, good_sha) == good_sha
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        download_weights.verify_file_sha256(sample, "0" * 64)


def test_download_item_sha256_verify_cache_and_mismatch(tmp_path):
    payload_by_file = {
        "model_022888.pt": b"base-weights",
        "meta_022888.json": b'{"step": 22888}',
        "model_000934.pt": b"sft-weights",
        "meta_000934.json": b'{"step": 934}',
        "tokenizer.pkl": b"tok-pkl",
        "token_bytes.pt": b"tok-bytes",
    }
    sha_map = {k: hashlib.sha256(v).hexdigest() for k, v in payload_by_file.items()}

    def fake_urlopen(req, timeout=60.0):
        fname = req.full_url.rsplit("/", 1)[-1]
        return _FakeHTTPResponse(payload_by_file[fname])

    with mock.patch.object(download_weights, "VERIFIED_SHA256", sha_map):
        with mock.patch.object(download_weights.urllib.request, "urlopen", side_effect=fake_urlopen) as m_open:
            rc = download_weights.main(["--variant", "base", "--out-dir", str(tmp_path)])
            assert rc == 0
            assert m_open.call_count == 4

        assert (tmp_path / "base_checkpoints/gpt2_loop_d1024/model_022888.pt").read_bytes() == b"base-weights"
        assert (tmp_path / "base_checkpoints/gpt2_loop_d1024/meta_022888.json").read_bytes() == b'{"step": 22888}'
        assert (tmp_path / "tokenizer/tokenizer.pkl").read_bytes() == b"tok-pkl"
        assert (tmp_path / "tokenizer/token_bytes.pt").read_bytes() == b"tok-bytes"
        assert not (tmp_path / "chatsft_checkpoints/gpt2_loop_d1024/model_000934.pt").exists()

        # Re-run with valid cached files -> zero network fetches
        with mock.patch.object(download_weights.urllib.request, "urlopen", side_effect=fake_urlopen) as m_open_cached:
            rc2 = download_weights.main(["--variant", "base", "--out-dir", str(tmp_path)])
            assert rc2 == 0
            assert m_open_cached.call_count == 0

        # Mismatched downloaded payload must reject and leave destination intact/absent
        bad_item = download_weights.DownloadItem(
            filename="model_000934.pt",
            url="https://github.com/vacamangadass-gif/nanoloop/releases/download/v1.0.0/model_000934.pt",
            dest=tmp_path / "chatsft_checkpoints/gpt2_loop_d1024/model_000934.pt",
            expected_sha256="f" * 64,
        )
        with mock.patch.object(download_weights.urllib.request, "urlopen", side_effect=fake_urlopen):
            with pytest.raises(ValueError, match="SHA256 mismatch"):
                download_weights.download_item(bad_item, skip_verify=False)
        assert not bad_item.dest.exists()
        assert not bad_item.dest.with_name(bad_item.dest.name + ".tmp").exists()

        # --skip-verify succeeds without expected_sha256
        no_sha_item = download_weights.DownloadItem(
            filename="model_000934.pt",
            url=bad_item.url,
            dest=bad_item.dest,
            expected_sha256=None,
        )
        with mock.patch.object(download_weights.urllib.request, "urlopen", side_effect=fake_urlopen):
            status = download_weights.download_item(no_sha_item, skip_verify=True)
            assert status == "downloaded"
        assert no_sha_item.dest.read_bytes() == b"sft-weights"
