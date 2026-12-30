"""
在沙箱中执行来自 LLM 的 Python 代码的工具。
灵感来自 OpenAI HumanEval 代码：
https://github.com/openai/human-eval/blob/master/human_eval/execution.py

代码在一个全新的 Python 子进程中运行。覆盖的内容：
- 每次执行都在自己的进程里运行（超时会被父进程强制杀死）
- 全新的解释器：无法访问父进程内存，环境变量也被清理过
- 通过 rlimits 强制内存限制（默认 256MB）
- stdout 和 stderr 会被捕获，stdin 被禁用
- 代码在临时目录中运行，运行后目录会被删除
- 破坏性函数被禁用（例如：os.system、os.kill、shutil.rmtree、subprocess.Popen）

未覆盖的内容：
- 不是真正的安全沙箱
- 网络访问没有被阻断（例如可以打开 socket）
- Python 的动态特性（例如 ctypes）可能绕过限制
- 没有内核级隔离（没有 seccomp、容器或虚拟化）

总的来说，这个沙箱适合用于评估生成的代码，能防止意外破坏性行为，
但对恶意的对抗性代码并不安全。
"""

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional

# -----------------------------------------------------------------------------

@dataclass
class ExecutionResult:
    """在沙箱中执行 Python 代码的结果。"""
    success: bool
    stdout: str
    stderr: str
    error: Optional[str] = None
    timeout: bool = False
    memory_exceeded: bool = False


# guard 代码在不可信代码之前运行于子进程中。它施加资源限制并禁用
# 破坏性函数，以防意外（fork 炸弹、删除文件、杀死其他进程……）。
# 对抗性代码可以轻易绕过它，见上面的 docstring。
GUARD = r"""
import faulthandler, builtins, os, shutil, subprocess, sys
maximum_memory_bytes = {maximum_memory_bytes}
if maximum_memory_bytes is not None and sys.platform != "darwin":
    # (macOS 上资源限制调用似乎会失败，跳过)
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
    resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
    resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))
faulthandler.disable()
builtins.exit = None
builtins.quit = None
builtins.help = None
os.environ["OMP_NUM_THREADS"] = "1"
for name in ("kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir",
             "setuid", "fork", "forkpty", "killpg", "rename", "renames", "truncate",
             "replace", "unlink", "fchmod", "fchown", "chmod", "chown", "chroot",
             "lchflags", "lchmod", "lchown", "getcwd", "chdir"):
    setattr(os, name, None)
for name in ("rmtree", "move", "chown"):
    setattr(shutil, name, None)
subprocess.Popen = None
for name in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
    sys.modules[name] = None
"""


def execute_code(
    code: str,
    timeout: float = 5.0, # 默认 5 秒
    maximum_memory_bytes: Optional[int] = 256 * 1024 * 1024, # 默认 256MB
) -> ExecutionResult:
    """
    在沙箱环境中执行 Python 代码。

    参数：
        code: 要执行的 Python 代码字符串
        timeout: 最大执行时间（秒，默认 5.0）
        maximum_memory_bytes: 内存限制（字节，默认 256MB，None 表示不限制）

    返回：
        带有成功状态、stdout/stderr 和错误信息的 ExecutionResult

    示例：
        >>> result = execute_code("print('hello world')")
        >>> result.success
        True
        >>> result.stdout
        'hello world\\n'
    """
    # guard 先运行，然后运行不可信代码（使用全新 globals，代码以 repr 字面量传入）
    guard = GUARD.format(maximum_memory_bytes=maximum_memory_bytes)
    program = guard + f"\nexec(compile({code!r}, '<llm>', 'exec'), {{'__name__': '__main__'}})\n"

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            process = subprocess.run(
                [sys.executable, "-c", program],
                cwd=tmpdir, # 写入的文件落在临时目录里，之后会被删除
                env={"PATH": "/usr/bin:/bin"}, # 清理环境变量
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            # subprocess.run 超时时会杀死子进程
            return ExecutionResult(
                success=False,
                stdout="",
                stderr="",
                error="Execution timed out (process killed)",
                timeout=True,
            )

    success = process.returncode == 0
    stderr = process.stderr
    # traceback 的最后一行标识了异常类型，例如 "TypeError: ..."
    error = None if success else (stderr.strip().splitlines() or ["Execution failed"])[-1]
    memory_exceeded = "MemoryError" in stderr
    result = ExecutionResult(
        success=success,
        stdout=process.stdout,
        stderr=stderr,
        error=error,
        memory_exceeded=memory_exceeded,
    )
    return result
