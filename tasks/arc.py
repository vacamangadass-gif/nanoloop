"""
来自 Allen AI 的 ARC 数据集。
https://huggingface.co/datasets/allenai/ai2_arc
"""

from tasks.common import Task, load_hub_dataset, render_mc

class ARC(Task):

    def __init__(self, subset, split, **kwargs):
        super().__init__(**kwargs)
        assert subset in ["ARC-Easy", "ARC-Challenge"], "ARC subset must be ARC-Easy or ARC-Challenge"
        assert split in ["train", "validation", "test"], "ARC split must be train|validation|test"
        self.ds = load_hub_dataset("allenai/ai2_arc", subset, split=split).shuffle(seed=42)

    @property
    def eval_type(self):
        return 'categorical'

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        row = self.ds[index]
        question = row["question"] # 问题文本
        choices = row["choices"]["text"] # 每个选项的文本
        answer_string = row["answerKey"] # 例如 "A", "B", "C", "D"
        letters = row["choices"]["label"] # 例如 ["A", "B", "C", "D"]
        assert answer_string in letters, f"ARC answer {answer_string} must be one of {letters}" # 健全性检查
        # 创建并返回 Conversation 对象
        user_message = render_mc(question, letters, choices)
        messages = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": answer_string}
        ]
        conversation = {
            "messages": messages,
            "letters": letters, # 在评测时很有用，以便我们将助手的预测范围缩小并限制在这些字母之一
        }
        return conversation

    def evaluate(self, conversation, assistant_response):
        # 严格来说此处的 assert 并非必须，但按照我们目前的评测方式，我们期望它为 True
        # 保留该 assert 以防止误操作，未来若有需要可以移除。
        assert assistant_response in conversation['letters'], f"ARC answer {assistant_response} is expected to be one of {conversation['letters']}"
        assistant_message = conversation['messages'][-1]['content'] # 例如 "A"
        return assistant_response == assistant_message
