"""
入库错误分类与重试策略

对应策划书痛点 3.2「异常处理（回滚 / 重试）」的可验证信号：
  - 每步工具调用是否有超时、重试与幂等约束
  - 失败后能否从中间步骤恢复

原来的问题：所有异常一视同仁地重试。但解析失败（文件本身坏了）重试一百次也没用，
只会拖慢整批；而向量化失败（显存不足、模型临时异常）往往是可恢复的，重试才有意义。

分类规则：
  PARSE    文档解析失败（格式损坏 / 编码问题）        -> 不重试
  EMPTY    内容为空或过短（清洗后不足 min_chunk）     -> 不重试
  EMBED    向量化失败（OOM / 模型异常）               -> 可重试
  STORE    写入向量库失败（磁盘 / 索引异常）          -> 可重试
  UNKNOWN  未预期的异常                               -> 可重试（有限次）

同时提供 `IngestError`，让入库管线能显式标注失败类型，
状态文件里记录 kind / retryable，便于事后归因。
"""
from __future__ import annotations

from enum import Enum
from typing import Optional, Tuple


class ErrorKind(str, Enum):
    PARSE = "parse"
    EMPTY = "empty"
    EMBED = "embed"
    STORE = "store"
    UNKNOWN = "unknown"


# 哪些类型值得重试：临时性/环境性问题重试有意义，数据本身的问题重试没意义
RETRYABLE = {ErrorKind.EMBED, ErrorKind.STORE, ErrorKind.UNKNOWN}

# 面向使用者的处置建议
ADVICE = {
    ErrorKind.PARSE: "检查文件是否损坏或编码异常，必要时转换格式后重试",
    ErrorKind.EMPTY: "文档清洗后内容为空或过短，确认是否需要纳入语料",
    ErrorKind.EMBED: "向量化失败，检查模型文件与内存占用后重跑",
    ErrorKind.STORE: "写入向量库失败，检查磁盘空间与索引文件权限后重跑",
    ErrorKind.UNKNOWN: "未预期异常，查看日志定位具体步骤后重跑",
}


class IngestError(Exception):
    """带类型的入库异常。"""

    def __init__(self, kind: ErrorKind, message: str, cause: Optional[BaseException] = None):
        super().__init__(message)
        self.kind = kind
        self.cause = cause

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE

    def to_dict(self) -> dict:
        return {
            "kind": self.kind.value,
            "message": str(self),
            "retryable": self.retryable,
            "advice": ADVICE.get(self.kind, ""),
            "cause": type(self.cause).__name__ if self.cause else None,
        }


def classify(exc: BaseException) -> Tuple[ErrorKind, bool]:
    """
    把任意异常归类。

    优先看显式标注的 IngestError；其次按异常类型与消息特征判断。
    返回 (kind, retryable)。
    """
    if isinstance(exc, IngestError):
        return exc.kind, exc.retryable

    msg = str(exc) or ""
    low = msg.lower()

    # 内容类：清洗后为空 / 分块为空
    if "为空" in msg or "无有效内容" in msg or "没有可处理" in msg:
        return ErrorKind.EMPTY, False

    # 解析类：解析器抛出的格式/编码错误
    if isinstance(exc, (UnicodeDecodeError, IsADirectoryError)):
        return ErrorKind.PARSE, False
    if "解析" in msg or "parse" in low or "unsupported" in low or "格式" in msg:
        return ErrorKind.PARSE, False

    # 向量化类
    if "向量化" in msg or "embedding" in low or "encode" in low or "onnx" in low or "tokeniz" in low:
        return ErrorKind.EMBED, True
    if isinstance(exc, MemoryError):
        return ErrorKind.EMBED, True

    # 入库类
    if "入库失败" in msg or "add_documents" in low or "faiss" in low or "index" in low:
        return ErrorKind.STORE, True
    if isinstance(exc, (OSError, IOError)):
        return ErrorKind.STORE, True

    return ErrorKind.UNKNOWN, True


def describe(exc: BaseException) -> str:
    """一行可读的失败描述，写进状态文件与终端输出。"""
    kind, retryable = classify(exc)
    mark = "可重试" if retryable else "不重试"
    return f"[{kind.value}/{mark}] {type(exc).__name__}: {exc}"
