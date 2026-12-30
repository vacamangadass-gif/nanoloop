"""
HuggingFace 出品的 SmolTalk。优质的“通用”对话数据集。
https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk
我们使用的是 "smol" 版本，它更适合较小规模的模型。
"""

from tasks.common import Task, load_hub_dataset

class SmolTalk(Task):
    """ smol-smoltalk 数据集。训练集 46 万行，测试集 2.4 万行。 """

    def __init__(self, split, **kwargs):
        super().__init__(**kwargs)
        assert split in ["train", "test"], "SmolTalk split must be train|test"
        self.ds = load_hub_dataset("HuggingFaceTB/smol-smoltalk", split=split).shuffle(seed=42)
        self.length = len(self.ds)

    def num_examples(self):
        return self.length

    def get_example(self, index):
        row = self.ds[index]
        messages = row["messages"]
        # ---------------------------------------------------------------------
        # 此处进行健全性检查断言
        # TODO: 后续可以移除这些断言，目前主要是避免误操作
        # 开头可能包含可选的 system 消息
        assert len(messages) >= 1
        first_message = messages[0]
        if first_message["role"] == "system":
            rest_messages = messages[1:] # 可选的 system 消息是允许的
        else:
            rest_messages = messages
        assert len(rest_messages) >= 2, "SmolTalk messages must have at least 2 messages"
        for i, message in enumerate(rest_messages):
            # user 与 assistant 交替出现：user,assistant,user,assistant,...
            expected_role = "user" if i % 2 == 0 else "assistant"
            assert message["role"] == expected_role, f"Message {i} has role {message['role']} but should be {expected_role}"
            assert isinstance(message["content"], str), "Content must be a string"
        # ---------------------------------------------------------------------
        # 创建并返回 Conversation 对象（输出 system 消息也是可以的）
        conversation = {
            "messages": messages,
        }
        return conversation
