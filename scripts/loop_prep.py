"""
Data and tokenizer preparation for nanochat-loop experiments.

Builds or reuses a V=8192 RustBPE tokenizer and packs ClimbMix-400B documents
into flat uint16 BOS-delimited binary token streams (`train.bin`, `val.bin`,
`heldout.bin`) alongside a verified `manifest.json` with SHA-256 checksums.

Examples:
    python -m scripts.loop_prep --data-dir /content/nanochat_data --vocab-size 8192 \
        --train-tokens 500000000 --val-tokens 1048576 --heldout-tokens 1048576 --shards 16

    python -m scripts.loop_prep --source-parquet-dir /path/to/climbmix \
        --data-dir /tmp/nanoloop_smoke_data --vocab-size 8192 \
        --train-tokens 200000 --val-tokens 32768 --heldout-tokens 32768 \
        --shards 1 --tokenizer-chars 200000
"""

from __future__ import annotations

import os
import json
import time
import shutil
import hashlib
import argparse
from multiprocessing import Pool
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq
import torch

from nanochat import dataset
from nanochat.common import get_base_dir
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS


FORMAT_VERSION = 1
DOC_ENCODE_BATCH = 128
HASH_CHUNK_BYTES = 4 * 1024 * 1024


def sha256_file(path: str) -> str:
    """Compute SHA-256 hex digest of a file using fixed-size streaming reads."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_json_save(obj: dict, path: str) -> None:
    """Atomically write JSON with fsync and os.replace."""
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def atomic_copy(src: str, dst: str) -> None:
    """Atomically copy src to dst via temporary file and os.replace."""
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp_path = dst + ".tmp"
    shutil.copyfile(src, tmp_path)
    with open(tmp_path, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp_path, dst)


def atomic_torch_save(obj: object, path: str) -> None:
    """Atomically save a torch tensor/object via temporary file and os.replace."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def validate_tokenizer_dir(tok_dir: str, expected_vocab_size: int) -> tuple[RustBPETokenizer, torch.Tensor] | None:
    """Load and validate tokenizer.pkl and token_bytes.pt from tok_dir if present."""
    pkl_path = os.path.join(tok_dir, "tokenizer.pkl")
    tb_path = os.path.join(tok_dir, "token_bytes.pt")
    if not (os.path.isfile(pkl_path) and os.path.isfile(tb_path)):
        return None
    try:
        tok = RustBPETokenizer.from_directory(tok_dir)
        token_bytes = torch.load(tb_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        print(f"Warning: failed to load cached tokenizer from {tok_dir}: {exc}")
        return None

    if tok.get_vocab_size() != expected_vocab_size:
        print(
            f"Cached tokenizer vocab_size={tok.get_vocab_size()} != requested {expected_vocab_size}; rebuilding."
        )
        return None
    if token_bytes.shape != (expected_vocab_size,):
        print(
            f"Cached token_bytes shape={tuple(token_bytes.shape)} != ({expected_vocab_size},); rebuilding."
        )
        return None
    bos_id = tok.get_bos_token_id()
    if int(token_bytes[bos_id].item()) != 0:
        print(f"Cached token_bytes[{bos_id}] != 0 for BOS token; rebuilding.")
        return None
    return tok, token_bytes


def compute_token_bytes(tok: RustBPETokenizer) -> torch.Tensor:
    """Build (vocab_size,) int32 tensor mapping each token id to its UTF-8 byte length (0 for specials)."""
    vocab_size = tok.get_vocab_size()
    special_ids = {tok.encode_special(s) for s in tok.get_special_tokens()}
    counts = []
    for tid in range(vocab_size):
        if tid in special_ids:
            counts.append(0)
        else:
            counts.append(len(tok.decode_single_token_bytes(tid)))
    return torch.tensor(counts, dtype=torch.int32, device="cpu")


def save_tokenizer_bundle(tok: RustBPETokenizer, token_bytes: torch.Tensor, target_dir: str) -> None:
    """Atomically save tokenizer.pkl and token_bytes.pt into target_dir."""
    os.makedirs(target_dir, exist_ok=True)
    tmp_dir = os.path.join(target_dir, ".tok_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    tok.save(tmp_dir)
    os.replace(os.path.join(tmp_dir, "tokenizer.pkl"), os.path.join(target_dir, "tokenizer.pkl"))
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass
    atomic_torch_save(token_bytes, os.path.join(target_dir, "token_bytes.pt"))


def download_shards(indices: list[int], num_workers: int) -> list[str]:
    """Download requested ClimbMix parquet shard indices via nanochat.dataset."""
    os.makedirs(dataset.DATA_DIR, exist_ok=True)
    missing = [
        idx
        for idx in indices
        if not os.path.isfile(os.path.join(dataset.DATA_DIR, dataset.index_to_filename(idx)))
    ]
    if missing:
        workers = max(1, min(num_workers, len(missing)))
        print(f"Downloading {len(missing)} parquet shard(s) to {dataset.DATA_DIR} using {workers} worker(s)...")
        if workers == 1:
            results = [dataset.download_single_file(idx) for idx in missing]
        else:
            with Pool(processes=workers) as pool:
                results = pool.map(dataset.download_single_file, missing)
        if not all(results):
            failed = [idx for idx, ok in zip(missing, results) if not ok]
            raise RuntimeError(f"Failed to download ClimbMix shard indices: {failed}")

    paths = [os.path.join(dataset.DATA_DIR, dataset.index_to_filename(idx)) for idx in indices]
    for p in paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Expected downloaded shard missing: {p}")
    return paths


def resolve_parquet_sources(
    source_parquet_dir: str | None,
    requested_shards: int,
    download_workers: int,
) -> tuple[list[str], str, int]:
    """
    Resolve initial train parquet paths and the held-out/val parquet path (shard_06542.parquet).

    Returns:
        (train_paths, val_path, next_auto_shard_index)
    """
    val_filename = dataset.index_to_filename(dataset.MAX_SHARD)

    if source_parquet_dir is not None:
        if not os.path.isdir(source_parquet_dir):
            raise FileNotFoundError(f"--source-parquet-dir does not exist: {source_parquet_dir}")
        all_parquets = sorted(
            os.path.join(source_parquet_dir, f)
            for f in os.listdir(source_parquet_dir)
            if f.endswith(".parquet") and not f.endswith(".tmp")
        )
        if not all_parquets:
            raise FileNotFoundError(f"No .parquet files found in {source_parquet_dir}")

        val_candidates = [p for p in all_parquets if os.path.basename(p) == val_filename]
        if val_candidates:
            val_path = val_candidates[0]
            train_candidates = [p for p in all_parquets if p != val_path]
        else:
            if len(all_parquets) < 2:
                raise FileNotFoundError(
                    f"Expected {val_filename} plus at least 1 train shard in {source_parquet_dir}"
                )
            val_path = all_parquets[-1]
            train_candidates = all_parquets[:-1]
            print(f"Warning: {val_filename} not found in {source_parquet_dir}; using {os.path.basename(val_path)} for val/heldout.")

        if not train_candidates:
            raise FileNotFoundError(f"No training parquet shards found in {source_parquet_dir}")

        if requested_shards > 0:
            train_paths = train_candidates[:requested_shards]
        else:
            train_paths = train_candidates
        return train_paths, val_path, dataset.MAX_SHARD

    initial_count = requested_shards if requested_shards > 0 else 16
    initial_count = min(initial_count, dataset.MAX_SHARD)
    if initial_count <= 0:
        raise ValueError(f"Invalid train shard count: {initial_count}")

    train_indices = list(range(initial_count))
    paths = download_shards(train_indices + [dataset.MAX_SHARD], download_workers)
    return paths[:-1], paths[-1], initial_count


def iter_parquet_texts(parquet_paths: list[str]) -> Iterator[str]:
    """Yield document strings sequentially from a list of parquet files."""
    for path in parquet_paths:
        pf = pq.ParquetFile(path)
        for rg_idx in range(pf.num_row_groups):
            texts = pf.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
            for doc in texts:
                if doc is not None:
                    yield doc


def train_bpe_tokenizer(
    train_paths: list[str],
    vocab_size: int,
    max_chars: int,
    doc_cap: int,
    allow_auto_download: bool,
    next_shard_idx: int,
    download_workers: int,
) -> tuple[RustBPETokenizer, torch.Tensor, list[str], int]:
    """Train RustBPE tokenizer on training shards up to max_chars."""
    print(f"Training RustBPE tokenizer (vocab_size={vocab_size}, max_chars={max_chars:,}, doc_cap={doc_cap:,})...")
    used_paths = list(train_paths)

    def text_iterator() -> Iterator[str]:
        nonlocal next_shard_idx
        nchars = 0
        idx = 0
        while True:
            while idx < len(used_paths):
                path = used_paths[idx]
                idx += 1
                pf = pq.ParquetFile(path)
                for rg_idx in range(pf.num_row_groups):
                    texts = pf.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
                    for doc in texts:
                        if not isinstance(doc, str):
                            continue
                        if len(doc) > doc_cap:
                            doc = doc[:doc_cap]
                        nchars += len(doc)
                        yield doc
                        if nchars >= max_chars:
                            return
            if allow_auto_download and next_shard_idx < dataset.MAX_SHARD:
                extra = download_shards([next_shard_idx], min(1, download_workers))
                used_paths.extend(extra)
                next_shard_idx += 1
            else:
                if nchars == 0:
                    raise RuntimeError("No documents read while training tokenizer.")
                print(
                    f"Warning: reached end of available train shards after {nchars:,} chars "
                    f"(requested {max_chars:,})."
                )
                return

    t0 = time.perf_counter()
    tok = RustBPETokenizer.train_from_iterator(text_iterator(), vocab_size)
    dt = time.perf_counter() - t0

    sanity = (
        "Hello world! Numbers: 123, 4567, 89. "
        "Contractions: I'm, you're, it's. Symbols: @#$%^&*(). Unicode: 你好世界"
    )
    if tok.decode(tok.encode(sanity)) != sanity:
        raise RuntimeError("Tokenizer round-trip sanity check failed!")

    token_bytes = compute_token_bytes(tok)
    print(f"Trained tokenizer in {dt:.2f}s (vocab_size={tok.get_vocab_size()}, bos_token_id={tok.get_bos_token_id()}).")
    return tok, token_bytes, used_paths, next_shard_idx


def encode_docs_to_uint16(
    tok: RustBPETokenizer,
    docs: list[str],
    bos_id: int,
    vocab_size: int,
) -> np.ndarray:
    """Encode a batch of documents with BOS prepended and return a flat uint16 numpy array."""
    if not docs:
        return np.empty(0, dtype=np.uint16)
    token_lists = tok.encode(docs, prepend=bos_id, num_threads=4)
    total_len = sum(len(t) for t in token_lists)
    arr = np.empty(total_len, dtype=np.uint16)
    offset = 0
    for t in token_lists:
        n = len(t)
        if n == 0:
            continue
        sub = np.asarray(t, dtype=np.int64)
        if sub.min() < 0 or sub.max() >= vocab_size:
            raise ValueError(f"Token id out of uint16/vocab range [0, {vocab_size}): [{sub.min()}, {sub.max()}]")
        arr[offset : offset + n] = sub.astype(np.uint16)
        offset += n
    return arr


def pack_val_and_heldout(
    tok: RustBPETokenizer,
    val_parquet_path: str,
    val_out_path: str,
    heldout_out_path: str,
    val_tokens: int,
    heldout_tokens: int,
    vocab_size: int,
) -> tuple[str, str]:
    """
    Split shard_06542.parquet documents cleanly by parity (even -> val, odd -> heldout)
    into non-overlapping uint16 BOS-delimited token arrays.
    """
    bos_id = tok.get_bos_token_id()
    val_tmp = val_out_path + ".tmp"
    heldout_tmp = heldout_out_path + ".tmp"

    val_hasher = hashlib.sha256()
    heldout_hasher = hashlib.sha256()
    val_written = 0
    heldout_written = 0
    doc_idx = 0

    pf = pq.ParquetFile(val_parquet_path)
    with open(val_tmp, "wb") as fv, open(heldout_tmp, "wb") as fh:
        for rg_idx in range(pf.num_row_groups):
            if val_written >= val_tokens and heldout_written >= heldout_tokens:
                break
            texts = pf.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
            val_docs: list[str] = []
            heldout_docs: list[str] = []
            for doc in texts:
                if not isinstance(doc, str):
                    continue
                if doc_idx % 2 == 0:
                    if val_written < val_tokens:
                        val_docs.append(doc)
                else:
                    if heldout_written < heldout_tokens:
                        heldout_docs.append(doc)
                doc_idx += 1

            for start in range(0, len(val_docs), DOC_ENCODE_BATCH):
                if val_written >= val_tokens:
                    break
                arr = encode_docs_to_uint16(tok, val_docs[start : start + DOC_ENCODE_BATCH], bos_id, vocab_size)
                take = min(len(arr), val_tokens - val_written)
                if take > 0:
                    raw = arr[:take].tobytes()
                    fv.write(raw)
                    val_hasher.update(raw)
                    val_written += take

            for start in range(0, len(heldout_docs), DOC_ENCODE_BATCH):
                if heldout_written >= heldout_tokens:
                    break
                arr = encode_docs_to_uint16(tok, heldout_docs[start : start + DOC_ENCODE_BATCH], bos_id, vocab_size)
                take = min(len(arr), heldout_tokens - heldout_written)
                if take > 0:
                    raw = arr[:take].tobytes()
                    fh.write(raw)
                    heldout_hasher.update(raw)
                    heldout_written += take

        fv.flush()
        os.fsync(fv.fileno())
        fh.flush()
        os.fsync(fh.fileno())

    if val_written < val_tokens or heldout_written < heldout_tokens:
        for tmp in (val_tmp, heldout_tmp):
            if os.path.exists(tmp):
                os.remove(tmp)
        raise RuntimeError(
            f"Validation shard {val_parquet_path} exhausted before filling pools: "
            f"val={val_written:,}/{val_tokens:,}, heldout={heldout_written:,}/{heldout_tokens:,}"
        )

    os.replace(val_tmp, val_out_path)
    os.replace(heldout_tmp, heldout_out_path)
    return val_hasher.hexdigest(), heldout_hasher.hexdigest()


def pack_train_tokens(
    tok: RustBPETokenizer,
    train_paths: list[str],
    train_out_path: str,
    train_tokens: int,
    vocab_size: int,
    allow_auto_download: bool,
    next_shard_idx: int,
    download_workers: int,
) -> tuple[str, list[str]]:
    """Stream training shards into a flat uint16 BOS-delimited train.bin of exact length train_tokens."""
    bos_id = tok.get_bos_token_id()
    train_tmp = train_out_path + ".tmp"
    hasher = hashlib.sha256()
    written = 0
    used_files: list[str] = []
    all_paths = list(train_paths)
    path_idx = 0

    with open(train_tmp, "wb") as f:
        while written < train_tokens:
            if path_idx >= len(all_paths):
                if allow_auto_download and next_shard_idx < dataset.MAX_SHARD:
                    extra = download_shards([next_shard_idx], min(1, download_workers))
                    all_paths.extend(extra)
                    next_shard_idx += 1
                else:
                    break

            path = all_paths[path_idx]
            path_idx += 1
            used_files.append(os.path.basename(path))
            pf = pq.ParquetFile(path)

            for rg_idx in range(pf.num_row_groups):
                if written >= train_tokens:
                    break
                texts = pf.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
                docs = [d for d in texts if isinstance(d, str)]
                for start in range(0, len(docs), DOC_ENCODE_BATCH):
                    if written >= train_tokens:
                        break
                    arr = encode_docs_to_uint16(tok, docs[start : start + DOC_ENCODE_BATCH], bos_id, vocab_size)
                    take = min(len(arr), train_tokens - written)
                    if take > 0:
                        raw = arr[:take].tobytes()
                        f.write(raw)
                        hasher.update(raw)
                        written += take

        f.flush()
        os.fsync(f.fileno())

    if written < train_tokens:
        if os.path.exists(train_tmp):
            os.remove(train_tmp)
        raise RuntimeError(
            f"Train shards exhausted after {written:,}/{train_tokens:,} tokens across {len(used_files)} shards. "
            f"Increase --shards or provide more shards in --source-parquet-dir."
        )

    os.replace(train_tmp, train_out_path)
    return hasher.hexdigest(), used_files


def manifest_matches(args: argparse.Namespace, data_dir: str, tok_dir: str) -> dict | None:
    """
    Return existing manifest dict ONLY if manifest.json exists AND every config
    parameter, file size, and SHA-256 checksum matches cleanly.
    """
    manifest_path = os.path.join(data_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception:
        return None

    expected_source = os.path.abspath(args.source_parquet_dir) if args.source_parquet_dir else None
    checks = [
        manifest.get("format_version") == FORMAT_VERSION,
        manifest.get("dtype") == "uint16",
        manifest.get("vocab_size") == args.vocab_size,
        manifest.get("train_tokens") == args.train_tokens,
        manifest.get("val_tokens") == args.val_tokens,
        manifest.get("heldout_tokens") == args.heldout_tokens,
        manifest.get("requested_shards") == args.shards,
        manifest.get("tokenizer_chars") == args.tokenizer_chars,
        manifest.get("doc_cap") == args.doc_cap,
        manifest.get("source_parquet_dir") == expected_source,
    ]
    if not all(checks):
        return None

    sha_map = manifest.get("sha256")
    if not isinstance(sha_map, dict):
        return None

    required_files = {
        "train.bin": args.train_tokens * 2,
        "val.bin": args.val_tokens * 2,
        "heldout.bin": args.heldout_tokens * 2,
        "tokenizer.pkl": None,
        "token_bytes.pt": None,
    }
    for fname, expected_bytes in required_files.items():
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath):
            return None
        if expected_bytes is not None and os.path.getsize(fpath) != expected_bytes:
            return None
        expected_sha = sha_map.get(fname)
        if not expected_sha or sha256_file(fpath) != expected_sha:
            return None

    # If a persistent tokenizer_dir is specified and has a tokenizer, it must also match!
    if os.path.abspath(tok_dir) != os.path.abspath(data_dir):
        tok_pkl = os.path.join(tok_dir, "tokenizer.pkl")
        tb_pt = os.path.join(tok_dir, "token_bytes.pt")
        if os.path.isfile(tok_pkl) and sha256_file(tok_pkl) != sha_map.get("tokenizer.pkl"):
            return None
        if os.path.isfile(tb_pt) and sha256_file(tb_pt) != sha_map.get("token_bytes.pt"):
            return None

    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare uint16 ClimbMix datasets and V=8192 tokenizer for nanochat-loop")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.path.join(get_base_dir(), "loop_data"),
        help="Output directory for train.bin, val.bin, heldout.bin, tokenizer files, and manifest.json",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=str,
        default=None,
        help="Optional persistent directory to reuse/store tokenizer.pkl and token_bytes.pt (defaults to --data-dir)",
    )
    parser.add_argument("--vocab-size", type=int, default=8192, help="BPE vocabulary size (<= 65535 for uint16)")
    parser.add_argument("--train-tokens", type=int, default=500_000_000, help="Number of uint16 tokens to pack into train.bin")
    parser.add_argument("--val-tokens", type=int, default=1_048_576, help="Number of uint16 tokens to pack into val.bin")
    parser.add_argument("--heldout-tokens", type=int, default=1_048_576, help="Number of uint16 tokens to pack into heldout.bin")
    parser.add_argument(
        "--shards",
        type=int,
        default=16,
        help="Initial number of ClimbMix training shards (0 = auto/all available; auto-expands if downloading from HF)",
    )
    parser.add_argument("--tokenizer-chars", type=int, default=50_000_000, help="Characters used to train BPE tokenizer")
    parser.add_argument("--doc-cap", type=int, default=10_000, help="Max characters per document when training tokenizer")
    parser.add_argument(
        "--source-parquet-dir",
        type=str,
        default=None,
        help="Optional local directory containing ClimbMix .parquet shards (skips HuggingFace downloads)",
    )
    parser.add_argument("--download-workers", type=int, default=4, help="Parallel workers for HuggingFace shard downloads")
    parser.add_argument("--force", action="store_true", help="Rebuild even if manifest.json and SHA-256 checksums match")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    min_vocab = 256 + len(SPECIAL_TOKENS)
    if not (min_vocab <= args.vocab_size <= 65535):
        raise ValueError(f"--vocab-size must be in [{min_vocab}, 65535] for uint16 packing, got {args.vocab_size}")
    if args.train_tokens <= 0 or args.val_tokens <= 0 or args.heldout_tokens <= 0:
        raise ValueError("Token budgets (--train-tokens, --val-tokens, --heldout-tokens) must be > 0")

    data_dir = os.path.abspath(args.data_dir)
    tok_dir = os.path.abspath(args.tokenizer_dir) if args.tokenizer_dir else data_dir
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(tok_dir, exist_ok=True)

    if not args.force:
        existing = manifest_matches(args, data_dir, tok_dir)
        if existing is not None:
            print(
                f"Manifest verified ({os.path.join(data_dir, 'manifest.json')}): "
                f"vocab={existing['vocab_size']}, train={existing['train_tokens']:,}, "
                f"val={existing['val_tokens']:,}, heldout={existing['heldout_tokens']:,}. Skipping rebuild."
            )
            if tok_dir != data_dir:
                for fname in ("tokenizer.pkl", "token_bytes.pt"):
                    dst = os.path.join(tok_dir, fname)
                    if not os.path.isfile(dst):
                        atomic_copy(os.path.join(data_dir, fname), dst)
            return existing

    t_start = time.perf_counter()
    allow_auto_download = args.source_parquet_dir is None
    train_paths, val_path, next_shard_idx = resolve_parquet_sources(
        args.source_parquet_dir,
        args.shards,
        args.download_workers,
    )

    # Reuse tokenizer from tok_dir or data_dir if valid, else train from scratch
    loaded = validate_tokenizer_dir(tok_dir, args.vocab_size)
    if loaded is None and tok_dir != data_dir:
        loaded = validate_tokenizer_dir(data_dir, args.vocab_size)

    if loaded is not None:
        tok, token_bytes = loaded
        print(f"Reused existing tokenizer (vocab_size={tok.get_vocab_size()}, bos_token_id={tok.get_bos_token_id()}).")
        save_tokenizer_bundle(tok, token_bytes, data_dir)
        if tok_dir != data_dir:
            for fname in ("tokenizer.pkl", "token_bytes.pt"):
                if not os.path.isfile(os.path.join(tok_dir, fname)):
                    atomic_copy(os.path.join(data_dir, fname), os.path.join(tok_dir, fname))
    else:
        tok, token_bytes, train_paths, next_shard_idx = train_bpe_tokenizer(
            train_paths=train_paths,
            vocab_size=args.vocab_size,
            max_chars=args.tokenizer_chars,
            doc_cap=args.doc_cap,
            allow_auto_download=allow_auto_download,
            next_shard_idx=next_shard_idx,
            download_workers=args.download_workers,
        )
        save_tokenizer_bundle(tok, token_bytes, data_dir)
        if tok_dir != data_dir:
            for fname in ("tokenizer.pkl", "token_bytes.pt"):
                atomic_copy(os.path.join(data_dir, fname), os.path.join(tok_dir, fname))

    bos_token_id = tok.get_bos_token_id()

    val_bin = os.path.join(data_dir, "val.bin")
    heldout_bin = os.path.join(data_dir, "heldout.bin")
    print(
        f"Packing val ({args.val_tokens:,} tokens) and heldout ({args.heldout_tokens:,} tokens) "
        f"from {os.path.basename(val_path)}..."
    )
    val_sha, heldout_sha = pack_val_and_heldout(
        tok=tok,
        val_parquet_path=val_path,
        val_out_path=val_bin,
        heldout_out_path=heldout_bin,
        val_tokens=args.val_tokens,
        heldout_tokens=args.heldout_tokens,
        vocab_size=args.vocab_size,
    )

    train_bin = os.path.join(data_dir, "train.bin")
    print(f"Packing train ({args.train_tokens:,} uint16 tokens)...")
    train_sha, train_shards_used = pack_train_tokens(
        tok=tok,
        train_paths=train_paths,
        train_out_path=train_bin,
        train_tokens=args.train_tokens,
        vocab_size=args.vocab_size,
        allow_auto_download=allow_auto_download,
        next_shard_idx=next_shard_idx,
        download_workers=args.download_workers,
    )

    tok_pkl_path = os.path.join(data_dir, "tokenizer.pkl")
    tb_pt_path = os.path.join(data_dir, "token_bytes.pt")
    tok_sha = sha256_file(tok_pkl_path)
    tb_sha = sha256_file(tb_pt_path)

    manifest = {
        "format_version": FORMAT_VERSION,
        "dtype": "uint16",
        "vocab_size": args.vocab_size,
        "bos_token_id": bos_token_id,
        "train_tokens": args.train_tokens,
        "val_tokens": args.val_tokens,
        "heldout_tokens": args.heldout_tokens,
        "shards": train_shards_used,
        "val_shard": os.path.basename(val_path),
        "requested_shards": args.shards,
        "tokenizer_chars": args.tokenizer_chars,
        "doc_cap": args.doc_cap,
        "source_parquet_dir": os.path.abspath(args.source_parquet_dir) if args.source_parquet_dir else None,
        "files": {
            "train.bin": {"path": "train.bin", "sha256": train_sha, "bytes": os.path.getsize(train_bin), "tokens": args.train_tokens},
            "val.bin": {"path": "val.bin", "sha256": val_sha, "bytes": os.path.getsize(val_bin), "tokens": args.val_tokens},
            "heldout.bin": {"path": "heldout.bin", "sha256": heldout_sha, "bytes": os.path.getsize(heldout_bin), "tokens": args.heldout_tokens},
            "tokenizer.pkl": {"path": "tokenizer.pkl", "sha256": tok_sha, "bytes": os.path.getsize(tok_pkl_path)},
            "token_bytes.pt": {"path": "token_bytes.pt", "sha256": tb_sha, "bytes": os.path.getsize(tb_pt_path)},
        },
        "sha256": {
            "train.bin": train_sha,
            "val.bin": val_sha,
            "heldout.bin": heldout_sha,
            "tokenizer.pkl": tok_sha,
            "token_bytes.pt": tb_sha,
        },
    }
    manifest_path = os.path.join(data_dir, "manifest.json")
    atomic_json_save(manifest, manifest_path)

    elapsed = time.perf_counter() - t_start
    print(
        f"Prepared dataset in {elapsed:.2f}s -> {data_dir}\n"
        f"  train.bin:   {args.train_tokens:,} tokens ({os.path.getsize(train_bin) / 1e6:.2f} MB)\n"
        f"  val.bin:     {args.val_tokens:,} tokens ({os.path.getsize(val_bin) / 1e6:.2f} MB)\n"
        f"  heldout.bin: {args.heldout_tokens:,} tokens ({os.path.getsize(heldout_bin) / 1e6:.2f} MB)\n"
        f"  shards used: {len(train_shards_used)} train + {os.path.basename(val_path)}"
    )
    return manifest


if __name__ == "__main__":
    main()
