"""
在 HumanEval 数据集上评测对话模型。
顺便一提，该数据集名称容易引起误解，与人类评估无关。
它是一个代码基准测试。
"""

import re
from nanochat.execution import execute_code
from tasks.common import Task, load_hub_dataset

def extract_imports(prompt):
    """从代码块的开头提取 import 语句。"""
    imports = []
    for line in prompt.split('\n'):
        stripped = line.strip()
        if stripped.startswith('import ') or stripped.startswith('from '):
            imports.append(stripped)
        elif stripped and not stripped.startswith('#'):
            # 在首个非 import 且非注释行处停止
            break
    return '\n'.join(imports)

def extract_program(completion):
    """
    从 LLM 补全结果中提取 Python 代码。

    处理各种输出格式：
    - 包裹在 ```python ... ``` 或 ``` ... ``` 代码块中的代码
    - 无 markdown 代码块的纯代码
    - 代码块前后的额外文本

    如果找到代码块则返回首个代码块，否则返回整个补全内容。
    """
    # 尝试查找 markdown 代码块（```python 或普通 ```）
    # 匹配 ```python\n...\n``` 或 ```\n...\n```
    pattern = r'```(?:python)?\s*\n(.*?)\n```'
    matches = re.findall(pattern, completion, re.DOTALL)

    if matches:
        # 返回找到的首个代码块
        return matches[0].strip()

    # 未找到代码块，返回全部补全内容
    return completion.strip()

class HumanEval(Task):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 注意：该数据集没有命名子集，其在 hub 上的 parquet 配置为 "openai_humaneval"
        self.ds = load_hub_dataset("openai/openai_humaneval", subset="openai_humaneval", split="test").shuffle(seed=42)

    @property
    def eval_type(self):
        return 'generative'

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        """从数据集中获取单个题目。"""
        row = self.ds[index]
        prompt = row['prompt'] # HumanEval 中的 prompt 是程序的开头
        solution = row['canonical_solution'] # 程序的正确补全部分
        entry_point = row['entry_point'] # 要检查的函数名
        test = row['test'] # 测试用例
        complete_solution = f"{prompt}\n{solution}"
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": complete_solution},
        ]
        conversation = {
            "messages": messages,
            "entry_point": entry_point, # 评测时需要
            "test": test, # 评测时需要
        }
        return conversation

    def evaluate(self, conversation, completion):
        """给定 (conversation, completion)，返回补全是否成功的布尔值。"""
        # prompt 会包含 imports 和函数签名
        imports = extract_imports(conversation['messages'][0]['content'])
        # completion 通常会包含完整函数
        # 但并不总是包含所需的 import，因此我们手动在前面拼接上
        completion_code = extract_program(completion)
        program = (
            imports
            + "\n\n"
            + completion_code
            + "\n\n"
            + conversation['test']
            + "\n"
            + f"check({conversation['entry_point']})"
        )
        result = execute_code(program)
        success = result.success
        return success
