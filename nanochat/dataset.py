"""
基础/预训练数据集是一组 parquet 文件。
本文件包含以下工具：
- 遍历 parquet 文件，按文档产出（yield）
- 按需下载本地磁盘上尚不存在的文件

关于数据集是如何制备的，请参阅 `repackage_data_reference.py`。
"""

import os
import argparse
import time
import requests
import pyarrow.parquet as pq
from multiprocessing import Pool

from nanochat.common import get_base_dir

# -----------------------------------------------------------------------------
# 当前预训练数据集的具体信息

# 数据在互联网上的托管地址，按需从这里下载
BASE_URL = "https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main"
MAX_SHARD = 6542 # 最后一个数据分片是 shard_06542.parquet
index_to_filename = lambda index: f"shard_{index:05d}.parquet" # 文件名的格式
base_dir = get_base_dir()
DATA_DIR = os.path.join(base_dir, "base_data_climbmix")

# -----------------------------------------------------------------------------
# 这些工具函数对其他模块有用，可以/应该被导入

def list_parquet_files(data_dir=None, warn_on_legacy=False):
    """ 查看数据目录，返回所有 parquet 文件的完整路径。 """
    data_dir = DATA_DIR if data_dir is None else data_dir

    # 由于从 FinewebEdu-100B 升级到 ClimbMix-400B 而保留的兼容代码
    # 这段代码最终会被删除。
    if not os.path.exists(data_dir):
        if warn_on_legacy:
            print()
            print("=" * 80)
            print("  WARNING: DATASET UPGRADE REQUIRED")
            print("=" * 80)
            print()
            print(f"  Could not find: {data_dir}")
            print()
            print("  nanochat recently switched from FinewebEdu-100B to ClimbMix-400B.")
            print("  Everyone who does `git pull` as of March 4, 2026 is expected to see this message.")
            print("  To upgrade to the new ClimbMix-400B dataset, run these two commands:")
            print()
            print("    python -m nanochat.dataset -n 170     # download ~170 shards, enough for GPT-2, adjust as desired")
            print("    python -m scripts.tok_train           # re-train tokenizer on new ClimbMix data")
            print()
            print("  For now, falling back to your old FinewebEdu-100B dataset...")
            print("=" * 80)
            print()
        # 尝试回退到旧的数据目录
        data_dir = os.path.join(base_dir, "base_data")

    parquet_files = sorted([
        f for f in os.listdir(data_dir)
        if f.endswith('.parquet') and not f.endswith('.tmp')
    ])
    parquet_paths = [os.path.join(data_dir, f) for f in parquet_files]
    return parquet_paths

def parquets_iter_batched(split, start=0, step=1):
    """
    遍历数据集，按底层 row_group 成批产出，以提高效率。
    - split 可以是 "train" 或 "val"。最后一个 parquet 文件作为 val。
    - start/step 用于在 DDP 中跳过行。例如 start=rank, step=world_size
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    parquet_paths = list_parquet_files()
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]
    for filepath in parquet_paths:
        pf = pq.ParquetFile(filepath)
        for rg_idx in range(start, pf.num_row_groups, step):
            rg = pf.read_row_group(rg_idx)
            texts = rg.column('text').to_pylist()
            yield texts

# -----------------------------------------------------------------------------
def download_single_file(index):
    """ 下载单个索引对应的文件，带一些退避重试逻辑 """

    # 构造该文件的本地路径，若已存在则跳过
    filename = index_to_filename(index)
    filepath = os.path.join(DATA_DIR, filename)
    if os.path.exists(filepath):
        print(f"Skipping {filepath} (already exists)")
        return True

    # 构造该文件的远程 URL
    url = f"{BASE_URL}/{filename}"
    print(f"Downloading {filename}...")

    # 带重试地下载
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            # 先写入临时文件
            temp_path = filepath + f".tmp"
            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):  # 每次 1MB 分块
                    if chunk:
                        f.write(chunk)
            # 把临时文件移动到最终位置
            os.rename(temp_path, filepath)
            print(f"Successfully downloaded {filename}")
            return True

        except (requests.RequestException, IOError) as e:
            print(f"Attempt {attempt}/{max_attempts} failed for {filename}: {e}")
            # 清理任何不完整的文件
            for path in [filepath + f".tmp", filepath]:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except:
                        pass
            # 尝试几次，采用指数退避：2^attempt 秒
            if attempt < max_attempts:
                wait_time = 2 ** attempt
                print(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                print(f"Failed to download {filename} after {max_attempts} attempts")
                return False

    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="下载预训练数据集分片")
    parser.add_argument("-n", "--num-files", type=int, default=-1, help="要下载的训练分片数量（默认：-1），-1 = 禁用")
    parser.add_argument("-w", "--num-workers", type=int, default=4, help="并行下载的 worker 数量（默认：4）")
    args = parser.parse_args()

    # 准备输出目录
    os.makedirs(DATA_DIR, exist_ok=True)

    # 工作原理：用户通过 -n 参数指定要下载的训练分片数量。
    # 除此之外，验证分片*总是*会被下载，并被固定为最后一个分片。
    num_train_shards = MAX_SHARD if args.num_files == -1 else min(args.num_files, MAX_SHARD)
    ids_to_download = list(range(num_train_shards))
    ids_to_download.append(MAX_SHARD) # 总是下载验证分片

    # 下载各分片
    print(f"Downloading {len(ids_to_download)} shards using {args.num_workers} workers...")
    print(f"Target directory: {DATA_DIR}")
    print()
    with Pool(processes=args.num_workers) as pool:
        results = pool.map(download_single_file, ids_to_download)

    # 汇报结果
    successful = sum(1 for success in results if success)
    print(f"Done! Downloaded: {successful}/{len(ids_to_download)} shards to {DATA_DIR}")
