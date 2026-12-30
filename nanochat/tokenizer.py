"""
GPT-4 风格的 BPE 分词器：用 rustbpe 训练，用 tiktoken 推理。
"""

import os
import copy
from functools import lru_cache

SPECIAL_TOKENS = [
    # 每篇文档都以序列开始（BOS）token 开头，BOS 用于分隔文档
    "<|bos|>",
    # 下面的 token 只在微调阶段使用，用于把对话渲染成 token id
    "<|user_start|>", # 用户消息
    "<|user_end|>",
    "<|assistant_start|>", # 助手消息
    "<|assistant_end|>",
    "<|python_start|>", # 助手调用 python REPL 工具
    "<|python_end|>",
    "<|output_start|>", # python REPL 把输出回传给助手
    "<|output_end|>",
]

# 注意：这个切分模式与 GPT-4 不同，我们用 \p{N}{1,2} 而不是 \p{N}{1,3}
# 我这样做是因为不想在较小的词表上把太多 token "浪费" 在数字上。
# 我验证过 2 是 32K 词表的甜点。1 稍差，3 更差。
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

# -----------------------------------------------------------------------------
# 基于 rustbpe + tiktoken 组合的分词器
import pickle
import rustbpe
import tiktoken

class RustBPETokenizer:
    """tiktoken 的轻量封装（用于高效推理），但训练用 rustbpe"""

    def __init__(self, enc, bos_token):
        self.enc = enc
        self.bos_token_id = self.encode_special(bos_token)

    @classmethod
    def train_from_iterator(cls, text_iterator, vocab_size):
        # 1) 用 rustbpe 训练
        tokenizer = rustbpe.Tokenizer()
        # 特殊 token 会在后面的 __init__ 中插入，这里不训练它们
        vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)
        assert vocab_size_no_special >= 256, f"vocab_size_no_special must be at least 256, got {vocab_size_no_special}"
        tokenizer.train_from_iterator(text_iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)
        # 2) 构造配套的 tiktoken encoding 用于推理
        pattern = tokenizer.get_pattern()
        mergeable_ranks_list = tokenizer.get_mergeable_ranks()
        mergeable_ranks = {bytes(k): v for k, v in mergeable_ranks_list}
        tokens_offset = len(mergeable_ranks)
        special_tokens = {name: tokens_offset + i for i, name in enumerate(SPECIAL_TOKENS)}
        enc = tiktoken.Encoding(
            name="rustbpe",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks, # dict[bytes, int]（token 字节 -> 合并优先级 rank）
            special_tokens=special_tokens, # dict[str, int]（特殊 token 名 -> token id）
        )
        return cls(enc, "<|bos|>")

    @classmethod
    def from_directory(cls, tokenizer_dir):
        pickle_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
        with open(pickle_path, "rb") as f:
            enc = pickle.load(f)
        return cls(enc, "<|bos|>")

    @classmethod
    def from_pretrained(cls, tiktoken_name):
        # https://github.com/openai/tiktoken/blob/eedc8563/tiktoken_ext/openai_public.py
        enc = tiktoken.get_encoding(tiktoken_name)
        # tiktoken 把特殊文档分隔 token 叫做 "<|endoftext|>"
        # 是的，这很让人困惑，因为这个 token 几乎总是被*前置*在文档开头
        # 在推理等场景中，它最常用于向 LLM 表示新序列的开始
        # 所以在 nanochat 里我们一直用 "<|bos|>" 表示 "beginning of sequence"，
        # 但历史上它通常被称为 "<|endoftext|>"。
        return cls(enc, "<|endoftext|>")

    def get_vocab_size(self):
        return self.enc.n_vocab

    def get_special_tokens(self):
        return self.enc.special_tokens_set

    def id_to_token(self, id):
        return self.enc.decode([id])

    @lru_cache(maxsize=32)
    def encode_special(self, text):
        return self.enc.encode_single_token(text)

    def get_bos_token_id(self):
        return self.bos_token_id

    def encode(self, text, prepend=None, append=None, num_threads=8):
        # text 可以是字符串或字符串列表

        if prepend is not None:
            prepend_id = prepend if isinstance(prepend, int) else self.encode_special(prepend)
        if append is not None:
            append_id = append if isinstance(append, int) else self.encode_special(append)

        if isinstance(text, str):
            ids = self.enc.encode_ordinary(text)
            if prepend is not None:
                ids.insert(0, prepend_id) # TODO：这里有点低效？:( 嗯
            if append is not None:
                ids.append(append_id)
        elif isinstance(text, list):
            ids = self.enc.encode_ordinary_batch(text, num_threads=num_threads)
            if prepend is not None:
                for ids_row in ids:
                    ids_row.insert(0, prepend_id) # TODO：同上
            if append is not None:
                for ids_row in ids:
                    ids_row.append(append_id)
        else:
            raise ValueError(f"Invalid input type: {type(text)}")

        return ids

    def __call__(self, *args, **kwargs):
        return self.encode(*args, **kwargs)

    def decode(self, ids):
        return self.enc.decode(ids)

    def decode_single_token_bytes(self, token_id):
        return self.enc.decode_single_token_bytes(token_id)

    def save(self, tokenizer_dir):
        # 把 encoding 对象保存到磁盘
        os.makedirs(tokenizer_dir, exist_ok=True)
        pickle_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
        with open(pickle_path, "wb") as f:
            pickle.dump(self.enc, f)
        print(f"Saved tokenizer encoding to {pickle_path}")

    def render_conversation(self, conversation, max_tokens=2048):
        """
        把单个 Chat 对话（我们称之为 "doc" 或 "document"）tokenize。
        返回：
        - ids: list[int]，渲染后的对话 token id 列表
        - mask: list[int]，长度相同，mask = 1 表示期望 Assistant 训练的 token。
        """
        # 我们将返回的 ids、mask，以及一个帮助构建它们的辅助函数。
        ids, mask = [], []
        def add_tokens(token_ids, mask_val):
            if isinstance(token_ids, int):
                token_ids = [token_ids]
            ids.extend(token_ids)
            mask.extend([mask_val] * len(token_ids))

        # 有时第一条消息是系统消息……
        # => 把它和第二条（用户）消息合并
        if conversation["messages"][0]["role"] == "system":
            # 目前需要对对话做一些"手术"……
            conversation = copy.deepcopy(conversation) # 避免修改原始对象
            messages = conversation["messages"]
            assert messages[1]["role"] == "user", "System message must be followed by a user message"
            messages[1]["content"] = messages[0]["content"] + "\n\n" + messages[1]["content"]
            messages = messages[1:]
        else:
            messages = conversation["messages"]
        assert len(messages) >= 1, f"Conversation has less than 1 message: {messages}"

        # 取所有需要的特殊 token
        bos = self.get_bos_token_id()
        user_start, user_end = self.encode_special("<|user_start|>"), self.encode_special("<|user_end|>")
        assistant_start, assistant_end = self.encode_special("<|assistant_start|>"), self.encode_special("<|assistant_end|>")
        python_start, python_end = self.encode_special("<|python_start|>"), self.encode_special("<|python_end|>")
        output_start, output_end = self.encode_special("<|output_start|>"), self.encode_special("<|output_end|>")

        # 现在可以对对话进行 tokenize 了
        add_tokens(bos, 0)
        for i, message in enumerate(messages):

            # 对一些假设做健全性检查，防止踩坑
            must_be_from = "user" if i % 2 == 0 else "assistant"
            assert message["role"] == must_be_from, f"Message {i} is from {message['role']} but should be from {must_be_from}"

            # content 可以是简单的字符串，也可以是 parts 列表（例如包含工具调用）
            content = message["content"]

            if message["role"] == "user":
                assert isinstance(content, str), "User messages are simply expected to be strings"
                value_ids = self.encode(content)
                add_tokens(user_start, 0)
                add_tokens(value_ids, 0)
                add_tokens(user_end, 0)
            elif message["role"] == "assistant":
                add_tokens(assistant_start, 0)
                if isinstance(content, str):
                    # 简单字符串 => 直接加 token
                    value_ids = self.encode(content)
                    add_tokens(value_ids, 1)
                elif isinstance(content, list):
                    for part in content:
                        value_ids = self.encode(part["text"])
                        if part["type"] == "text":
                            # 字符串 part => 直接加 token
                            add_tokens(value_ids, 1)
                        elif part["type"] == "python":
                            # python 工具调用 => 把 token 包在 <|python_start|> 和 <|python_end|> 之间
                            add_tokens(python_start, 1)
                            add_tokens(value_ids, 1)
                            add_tokens(python_end, 1)
                        elif part["type"] == "python_output":
                            # python 输出 => 把 token 包在 <|output_start|> 和 <|output_end|> 之间
                            # 这些 token 都不参与监督，因为测试时这些 token 来自 Python
                            add_tokens(output_start, 0)
                            add_tokens(value_ids, 0)
                            add_tokens(output_end, 0)
                        else:
                            raise ValueError(f"Unknown part type: {part['type']}")
                else:
                    raise ValueError(f"Unknown content type: {type(content)}")
                add_tokens(assistant_end, 1)

        # 截断到最多 max_tokens 个 token（防止 OOM）
        ids = ids[:max_tokens]
        mask = mask[:max_tokens]
        return ids, mask

    def visualize_tokenization(self, ids, mask, with_token_id=False):
        """调试用的小工具：可视化 render_conversation 的分词结果"""
        RED = '\033[91m'
        GREEN = '\033[92m'
        RESET = '\033[0m'
        GRAY = '\033[90m'
        tokens = []
        for i, (token_id, mask_val) in enumerate(zip(ids, mask)):
            token_str = self.decode([token_id])
            color = GREEN if mask_val == 1 else RED
            tokens.append(f"{color}{token_str}{RESET}")
            if with_token_id:
                tokens.append(f"{GRAY}({token_id}){RESET}")
        return '|'.join(tokens)

    def render_for_completion(self, conversation):
        """
        强化学习阶段使用。在那个场景中，我们想
        渲染对话，为 Assistant 生成续写做准备。
        与 Chat SFT 的情况不同，这里不需要返回 mask。
        """
        # 我们需要做一些"手术"：弹出最后一条消息（Assistant 的）
        conversation = copy.deepcopy(conversation) # 避免修改原始对象
        messages = conversation["messages"]
        assert messages[-1]["role"] == "assistant", "Last message must be from the Assistant"
        messages.pop() # 原地移除最后一条消息（Assistant 的）

        # 现在对对话进行 tokenize
        ids, mask = self.render_conversation(conversation)

        # 最后，为了给 Assistant 生成续写做准备，追加 Assistant 开始 token
        assistant_start = self.encode_special("<|assistant_start|>")
        ids.append(assistant_start)
        return ids

# -----------------------------------------------------------------------------
# nanochat 特定的便捷函数

def get_tokenizer():
    from nanochat.common import get_base_dir
    base_dir = get_base_dir()
    tokenizer_dir = os.path.join(base_dir, "tokenizer")
    return RustBPETokenizer.from_directory(tokenizer_dir)

def get_token_bytes(device="cpu"):
    import torch
    from nanochat.common import get_base_dir
    base_dir = get_base_dir()
    tokenizer_dir = os.path.join(base_dir, "tokenizer")
    token_bytes_path = os.path.join(tokenizer_dir, "token_bytes.pt")
    assert os.path.exists(token_bytes_path), f"Token bytes not found at {token_bytes_path}? It gets written by tok_train.py"
    with open(token_bytes_path, "rb") as f:
        token_bytes = torch.load(f, map_location=device)
    return token_bytes
