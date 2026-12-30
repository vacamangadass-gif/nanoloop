"""
所有 Task 的基类。
Task 本质上是一个对话数据集，附带一些元数据，通常还包含评测标准。
任务示例：MMLU, ARC-Easy, ARC-Challenge, GSM8K, HumanEval, SmolTalk。
"""

import os
import json
import random
import urllib.request

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from nanochat.common import get_base_dir


class HubDataset:
    """
    HuggingFace datasets Dataset 的轻量级替代实现：包装一个 pyarrow
    Table，提供惰性行访问和带随机种子的打乱功能。
    """

    def __init__(self, table, permutation=None):
        self.table = table
        self.permutation = permutation

    def __len__(self):
        return self.table.num_rows

    def shuffle(self, seed):
        # 与 datasets.Dataset.shuffle(seed=seed) 完全一致，输出的行顺序相同
        permutation = np.random.default_rng(seed).permutation(len(self))
        return HubDataset(self.table, permutation)

    def __getitem__(self, index):
        physical_index = index if self.permutation is None else int(self.permutation[index])
        row = {column: self.table[column][physical_index].as_py() for column in self.table.column_names}
        return row


def load_hub_dataset(repo_id, subset="default", split="train"):
    """
    HuggingFace datasets.load_dataset(repo_id, subset, split=split) 的轻量级替代实现。
    Hub 上的每个数据集都有自动生成的 parquet 导出。我们通过 Hub API 列出 parquet
    分片，下载（仅一次）到本地缓存目录，并使用 pyarrow 读取。在 torchrun 下，仅有一个 rank 负责下载，其他 rank 等待。
    """
    base_dir = get_base_dir()
    slug = repo_id.replace("/", "--")
    shards_dir = os.path.join(base_dir, "task_data", slug, subset, split)
    # manifest 最后写入，因此它的存在意味着下载已完成
    manifest_path = os.path.join(shards_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        os.makedirs(shards_dir, exist_ok=True)
        with FileLock(manifest_path + ".lock"):
            # 仅有一个 rank 获取锁并下载，其他 rank 在此处阻塞，随后重新检查 manifest 并跳过下载
            if not os.path.exists(manifest_path):
                listing_url = f"https://huggingface.co/api/datasets/{repo_id}/parquet/{subset}/{split}"
                with urllib.request.urlopen(listing_url) as response:
                    shard_urls = json.loads(response.read())
                filenames = []
                for shard_index, shard_url in enumerate(shard_urls):
                    filename = f"{shard_index:05d}.parquet"
                    print(f"Downloading {shard_url} ...")
                    with urllib.request.urlopen(shard_url) as response:
                        content = response.read()
                    with open(os.path.join(shards_dir, filename), "wb") as f:
                        f.write(content)
                    filenames.append(filename)
                with open(manifest_path, "w") as f:
                    json.dump(filenames, f)
    with open(manifest_path, "r") as f:
        filenames = json.load(f)
    shard_paths = [os.path.join(shards_dir, filename) for filename in filenames]
    tables = [pq.read_table(path) for path in shard_paths]
    table = pa.concat_tables(tables)
    return HubDataset(table)


class Task:
    """
    Task 的基类。允许对底层数据集进行轻量级切片。
    """

    def __init__(self, start=0, stop=None, step=1):
        # 允许在数据集上建立轻量级的逻辑视图
        assert start >= 0, f"Start must be non-negative, got {start}"
        assert stop is None or stop >= start, f"Stop should be greater than or equal to start, got {stop} and {start}"
        assert step >= 1, f"Step must be strictly positive, got {step}"
        self.start = start
        self.stop = stop # 此处可能为 None
        self.step = step

    @property
    def eval_type(self):
        # 'generative' | 'categorical' 之一
        raise NotImplementedError

    def num_examples(self):
        raise NotImplementedError

    def get_example(self, index):
        raise NotImplementedError

    def __len__(self):
        start = self.start
        stop = self.num_examples() if self.stop is None else self.stop
        step = self.step
        span = stop - start
        num = (span + step - 1) // step # ceil_div(span, step)
        assert num >= 0, f"Negative number of examples???: {num}" # 防止误操作
        return num

    def __getitem__(self, index: int):
        assert isinstance(index, int), f"Index must be an integer, got {type(index)}"
        physical_index = self.start + index * self.step
        conversation = self.get_example(physical_index)
        return conversation

    def evaluate(self, problem, completion):
        raise NotImplementedError


class TaskMixture(Task):
    """
    对于 SFT 训练，在混合数据集上进行训练非常有用。
    小技巧：如果你希望对某个任务进行过采样（oversample），只需在列表中多次传入该任务即可。
    """

    def __init__(self, tasks, **kwargs):
        super().__init__(**kwargs)
        # tasks 是 Task 对象的列表
        self.tasks = tasks
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)
        # 构建所有 (task_idx, local_idx) 对的列表
        self.index_map = []
        for task_idx, task_length in enumerate(self.lengths):
            for local_idx in range(task_length):
                self.index_map.append((task_idx, local_idx))
        # 确定性打乱以在整个训练过程中混合各个任务
        rng = random.Random(42)
        rng.shuffle(self.index_map)
        # 注意：这虽然不是最优雅或最好的解决方案，但目前足够好用

    def num_examples(self):
        return self.num_conversations

    def get_example(self, index):
        """
        根据所有样本的确定性打乱顺序访问对话。
        这确保了在整个训练过程中各个任务充分混合，不受数据集大小差异的影响。
        """
        assert 0 <= index < self.num_conversations, f"Index {index} out of range for mixture with {self.num_conversations} conversations"
        task_idx, local_idx = self.index_map[index]
        return self.tasks[task_idx][local_idx]


class TaskSequence(Task):
    """
    对于 SFT 训练，有时我们希望按顺序在任务列表上进行训练。
    这对于需要训练课程（curriculum learning）的场景很有用。
    """

    def __init__(self, tasks, **kwargs):
        super().__init__(**kwargs)
        self.tasks = tasks
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)

    def num_examples(self):
        return self.num_conversations

    def get_example(self, index):
        assert 0 <= index < self.num_conversations, f"Index {index} out of range for sequence with {self.num_conversations} conversations"
        for task_idx, task_length in enumerate(self.lengths):
            if index < task_length:
                return self.tasks[task_idx][index]
            index -= task_length


def render_mc(question, letters, choices):
    """
    我们将使用的通用多选题（Multiple Choice）渲染格式。

    注意两个重要的设计决策：
    1)
    较大模型对此不太敏感，但较小模型更偏好将选项字母置于选项内容*之后*，这能产生更好的绑定效果。
    2)
    定界符 (=) 与选项字母之间没有空格。
    这至关重要，因为分词器对 " A" 和 "A" 的 token id 是不同的。助手的回复将仅是字母本身（即 "A"），
    因此确保 prompt 中也是完全相同的 token（即前面无空格的 "A"）非常关键。同样，大模型对此容忍度较高，
    但小模型对这些细节非常敏感。
    """
    query = f"Multiple Choice question: {question}\n"
    query += "".join([f"- {choice}={letter}\n" for letter, choice in zip(letters, choices)])
    query += "\nRespond only with the letter of the correct answer."
    return query


if __name__ == "__main__":
    # 对切片功能的轻量级测试
    from tasks.mmlu import MMLU

    ds = MMLU(subset="all", split="auxiliary_train")
    print("Length of MMLU: ", len(ds))
    ex = ds[5]
    print("5th example: ", ex)

    ds = MMLU(subset="all", split="auxiliary_train", start=5, stop=10)
    print("Length of sliced MMLU[5:10]: ", len(ds))
    print("0th example of sliced MMLU: ", ds[0])

    print("They match: ", ex == ds[0])
