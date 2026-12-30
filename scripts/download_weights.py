"""
Download NanoLoop GPT-2-loop (Read_XSA 12->20L, d=1024) release weights and tokenizer.

Usage:
    python -m scripts.download_weights
    python -m scripts.download_weights --variant sft
    python -m scripts.download_weights --variant base --out-dir ~/.cache/nanochat
    python -m scripts.download_weights --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REPO = "vacamangadass-gif/nanoloop"
DEFAULT_TAG = "v1.0.0"
MODEL_TAG = "gpt2_loop_d1024"
CHUNK_SIZE = 4 * 1024 * 1024

# Verified SHA256 hex digests for the v1.0.0 release assets.
VERIFIED_SHA256: dict[str, str] = {
    "model_022888.pt": "c4ed8cb59fd983ad89cc77d871e1072a8d87286da0a5bf1dccaf22b24c907ea8",
    "meta_022888.json": "7ecc45281b41349713b6f11ccbe93580f5c17148ab994fc99f318ac6e48e9b82",
    "model_000934.pt": "69cf9f63084ff8e04dfa6cd914599225a1bb05285d51bab3da0d357a6091ad2c",
    "meta_000934.json": "f066b060a8a3ee654a30bcbac28f2271bffe8d7d5db3bc1257fbda7a4e726405",
    "tokenizer.pkl": "ae73c5f7a960edc56022dfd46a653df2b9b38d84456e5e9f48eb5e02a60c21c2",
    "token_bytes.pt": "0bae8cf2ec0dc77c382412f9eb4ed74681d38f6453b1f378d8251ea32192844d",
}


@dataclass(frozen=True)
class ReleaseAsset:
    """Release file mapping from GitHub Release asset name to local cache path."""

    filename: str
    rel_path: str
    variants: tuple[str, ...]


RELEASE_ASSETS: tuple[ReleaseAsset, ...] = (
    ReleaseAsset(
        filename="model_022888.pt",
        rel_path=f"base_checkpoints/{MODEL_TAG}/model_022888.pt",
        variants=("all", "base"),
    ),
    ReleaseAsset(
        filename="meta_022888.json",
        rel_path=f"base_checkpoints/{MODEL_TAG}/meta_022888.json",
        variants=("all", "base"),
    ),
    ReleaseAsset(
        filename="model_000934.pt",
        rel_path=f"chatsft_checkpoints/{MODEL_TAG}/model_000934.pt",
        variants=("all", "sft"),
    ),
    ReleaseAsset(
        filename="meta_000934.json",
        rel_path=f"chatsft_checkpoints/{MODEL_TAG}/meta_000934.json",
        variants=("all", "sft"),
    ),
    ReleaseAsset(
        filename="tokenizer.pkl",
        rel_path="tokenizer/tokenizer.pkl",
        variants=("all", "base", "sft"),
    ),
    ReleaseAsset(
        filename="token_bytes.pt",
        rel_path="tokenizer/token_bytes.pt",
        variants=("all", "base", "sft"),
    ),
)


@dataclass(frozen=True)
class DownloadItem:
    """Resolved release asset URL, target local path, and optional expected SHA256."""

    filename: str
    url: str
    dest: Path
    expected_sha256: str | None


def resolve_default_out_dir() -> Path:
    """Return `$NANOCHAT_BASE_DIR` if set, otherwise `~/.cache/nanochat`."""
    env_dir = os.environ.get("NANOCHAT_BASE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "nanochat"


def build_download_url(repo: str, tag: str, filename: str) -> str:
    """Construct the GitHub Releases asset download URL."""
    clean_repo = repo.strip().strip("/")
    clean_tag = tag.strip()
    return f"https://github.com/{clean_repo}/releases/download/{clean_tag}/{filename}"


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse standard `sha256sum` text into `{basename: lowercase_hex}`."""
    checksums: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line: {raw_line!r}")
        digest, name = parts[0].lower(), parts[1].strip()
        if name.startswith("*"):
            name = name[1:]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid SHA256 digest {digest!r} for {name!r}")
        checksums[Path(name).name] = digest
    return checksums


def compute_sha256(path: Path, chunk_size: int = CHUNK_SIZE) -> str:
    """Compute lowercase SHA256 hex digest for a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    """Verify `path` matches `expected_sha256`, raising `ValueError` on mismatch."""
    expected = expected_sha256.strip().lower()
    actual = compute_sha256(path)
    if actual != expected:
        raise ValueError(
            f"SHA256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


def plan_downloads(
    variant: str,
    out_dir: Path,
    repo: str = DEFAULT_REPO,
    tag: str = DEFAULT_TAG,
    checksums: dict[str, str] | None = None,
) -> list[DownloadItem]:
    """Return ordered list of `DownloadItem` entries for the selected variant."""
    if variant not in ("all", "base", "sft"):
        raise ValueError(f"Unsupported variant: {variant!r}")
    lookup = VERIFIED_SHA256 if checksums is None else checksums
    items: list[DownloadItem] = []
    for asset in RELEASE_ASSETS:
        if variant in asset.variants:
            items.append(
                DownloadItem(
                    filename=asset.filename,
                    url=build_download_url(repo, tag, asset.filename),
                    dest=out_dir / asset.rel_path,
                    expected_sha256=lookup.get(asset.filename),
                )
            )
    return items


def fetch_remote_sha256sums(repo: str, tag: str, timeout: float = 30.0) -> dict[str, str]:
    """Attempt to fetch and parse `SHA256SUMS.txt` from the GitHub Release."""
    url = build_download_url(repo, tag, "SHA256SUMS.txt")
    req = urllib.request.Request(url, headers={"User-Agent": "nanoloop-download-weights/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return parse_sha256sums(raw)


def _format_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / 1024**3:.2f} GiB"
    if n >= 1024**2:
        return f"{n / 1024**2:.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def download_item(
    item: DownloadItem,
    skip_verify: bool = False,
    timeout: float = 60.0,
    stream=None,
) -> str:
    """
    Download a single `DownloadItem` atomically with progress and SHA256 verification.

    Returns status: `"cached"` if an existing valid file was reused, else `"downloaded"`.
    """
    out = stream or sys.stdout
    dest = item.dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.is_file():
        if skip_verify:
            print(f"[cached] {dest} (skip-verify)", file=out)
            return "cached"
        if item.expected_sha256:
            actual = compute_sha256(dest)
            if actual == item.expected_sha256.lower():
                print(f"[verified] {dest} ({actual[:12]}...)", file=out)
                return "cached"
            print(
                f"[re-download] {dest} checksum mismatch (got {actual[:12]}..., expected {item.expected_sha256[:12]}...)",
                file=out,
            )

    if not skip_verify and not item.expected_sha256:
        raise RuntimeError(
            f"No expected SHA256 checksum available for {item.filename}. "
            "Pass --skip-verify to bypass checksum verification."
        )

    tmp_path = dest.with_name(dest.name + ".tmp")
    req = urllib.request.Request(item.url, headers={"User-Agent": "nanoloop-download-weights/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_len_hdr = resp.headers.get("Content-Length")
            total_bytes = int(content_len_hdr) if content_len_hdr and content_len_hdr.isdigit() else None
            downloaded = 0
            last_report = time.monotonic()
            with open(tmp_path, "wb") as f:
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if now - last_report >= 1.0:
                        if total_bytes:
                            pct = 100.0 * downloaded / total_bytes
                            print(
                                f"  {item.filename}: {_format_bytes(downloaded)} / {_format_bytes(total_bytes)} ({pct:.1f}%)",
                                file=out,
                                flush=True,
                            )
                        else:
                            print(
                                f"  {item.filename}: {_format_bytes(downloaded)}",
                                file=out,
                                flush=True,
                            )
                        last_report = now
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass

        if not skip_verify and item.expected_sha256:
            digest = verify_file_sha256(tmp_path, item.expected_sha256)
            print(f"[verified] {item.filename} -> {dest} ({digest[:12]}...)", file=out)
        else:
            print(f"[downloaded] {item.filename} -> {dest}", file=out)

        os.replace(tmp_path, dest)
        return "downloaded"
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download NanoLoop GPT-2-loop release weights and tokenizer."
    )
    parser.add_argument(
        "--variant",
        choices=("all", "base", "sft"),
        default="all",
        help="Which checkpoint variant to download (default: all)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Target cache directory (default: $NANOCHAT_BASE_DIR or ~/.cache/nanochat)",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=DEFAULT_TAG,
        help=f"GitHub Release tag (default: {DEFAULT_TAG})",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=DEFAULT_REPO,
        help=f"GitHub repository owner/name (default: {DEFAULT_REPO})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned download URLs and destination paths without downloading",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip SHA256 verification",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_dir = args.out_dir.expanduser() if args.out_dir is not None else resolve_default_out_dir()

    checksums = dict(VERIFIED_SHA256) if (args.repo == DEFAULT_REPO and args.tag == DEFAULT_TAG) else {}
    items = plan_downloads(args.variant, out_dir, repo=args.repo, tag=args.tag, checksums=checksums)

    if args.dry_run:
        print(f"Dry run (variant={args.variant}, repo={args.repo}, tag={args.tag}, out_dir={out_dir}):")
        for item in items:
            sha_note = item.expected_sha256[:12] + "..." if item.expected_sha256 else "remote/none"
            print(f"  {item.url} -> {item.dest} [sha256={sha_note}]")
        return 0

    missing_hashes = [item.filename for item in items if not item.expected_sha256]
    if missing_hashes and not args.skip_verify:
        try:
            remote_sums = fetch_remote_sha256sums(args.repo, args.tag)
            checksums.update({k: v for k, v in remote_sums.items() if k not in checksums})
            items = plan_downloads(
                args.variant, out_dir, repo=args.repo, tag=args.tag, checksums=checksums
            )
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Missing checksums for {missing_hashes} and failed to fetch SHA256SUMS.txt: {exc}"
            ) from exc

    for item in items:
        download_item(item, skip_verify=args.skip_verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
