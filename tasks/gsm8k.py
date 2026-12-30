"""
GSM8K 评测。
https://huggingface.co/datasets/openai/gsm8k

题目示例：

问题：
Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?
答案：
Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.
Working 50 minutes, she earned 0.2 x 50 = $<<0.2*50=10>>10.
#### 10

请注意 GSM8K 在 << >> 标签内使用了工具调用。
"""

import re
from tasks.common import Task, load_hub_dataset


GSM_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
def extract_answer(completion):
    """
    提取 #### 标记之后的数值答案。
    遵循官方代码的归一化处理：
    https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/dataset.py#L28
    """
    match = GSM_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    return None


class GSM8K(Task):

    def __init__(self, subset, split, **kwargs):
        super().__init__(**kwargs)
        assert subset in ["main", "socratic"], "GSM8K subset must be main|socratic"
        assert split in ["train", "test"], "GSM8K split must be train|test"
        self.ds = load_hub_dataset("openai/gsm8k", subset, split=split).shuffle(seed=42)

    @property
    def eval_type(self):
        return 'generative'

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        """从数据集中获取单个题目。"""
        row = self.ds[index]
        question = row['question'] # 问题 prompt 字符串
        answer = row['answer'] # 完整解答及 #### 标记后答案的字符串
        # 创建并返回 Conversation 对象
        # 这比较繁琐，因为 GSM8K 使用了工具调用，我们需在此处进行解析。
        assistant_message_parts = []
        parts = re.split(r'(<<[^>]+>>)', answer)
        for part in parts:
            if part.startswith('<<') and part.endswith('>>'):
                # 这是一个计算器工具调用
                inner = part[2:-2]  # 移除 << >>
                # 拆分 = 以获取表达式和结果
                if '=' in inner:
                    expr, result = inner.rsplit('=', 1)
                else:
                    expr, result = inner, ""
                # 将工具调用添加为一个 part
                assistant_message_parts.append({"type": "python", "text": expr})
                # 将计算结果添加为一个 part
                assistant_message_parts.append({"type": "python_output", "text": result})
            else:
                # 工具调用之间的常规文本
                assistant_message_parts.append({"type": "text", "text": part})
        # 组合成完整对话
        messages = [
            {"role": "user", "content": question}, # 注意：简单字符串
            {"role": "assistant", "content": assistant_message_parts}, # 注意：part 列表（字典形式）
        ]
        conversation = {
            "messages": messages,
        }
        return conversation

    def evaluate(self, conversation, assistant_response):
        """
        给定 (conversation, completion)，返回评测结果（0 = 错误，1 = 正确）
        请注意：
        - conversation 同时包含 user 和 assistant 消息（包含真实标准答案）
        - assistant_response 通常是通过采样得到的候选 assistant 回复

        TODO: 技术上，assistant_response 应该是一个 Message（字符串或 part 列表）
              未来可以进行处理。目前先假定为字符串。
        """
        assert isinstance(assistant_response, str), "Assuming simple string response for now"
        # 首先提取真实标准答案
        assistant_message = conversation['messages'][-1]
        assert assistant_message['role'] == "assistant", "Last message must be from the Assistant"
        assert isinstance(assistant_message['content'], list), "This is expected to be a list of parts"
        last_text_part = assistant_message['content'][-1]['text'] # 包含 GSM8K 中的最终答案
        # 提取标准答案与预测答案
        ref_num = extract_answer(last_text_part)
        pred_num = extract_answer(assistant_response)
        # 比较并以 int 返回成功状态
        is_correct = int(pred_num == ref_num)
        return is_correct

    def reward(self, conversation, assistant_response):
        """
        在强化学习（RL）期间使用。为保持简单，直接复用上述评测逻辑。
        后续可以使其更丰富（例如格式匹配等）。
        """
        is_correct = self.evaluate(conversation, assistant_response)
        is_correct_float = float(is_correct)
        return is_correct_float
