"""
文本向量化模块

提供两种向量化器：

  - :class:`TextEmbedder`  : 基于 sentence-transformers 的真实语义向量（需要联网下载模型）
  - :class:`MockEmbedder`  : 无依赖的**确定性**哈希向量器，用于离线跑通全流程

MockEmbedder 早期版本用 ``np.random`` 生成向量，同一段文本每次结果都不同，
导致入库的向量和查询的向量不在同一个空间里，检索必然是噪声。现在改为基于字符
n-gram 的哈希向量（hashing trick）：

  * 同一段文本永远得到同一个向量 -> 索引可持久化、可复现
  * 共享 n-gram 越多的文本，余弦相似度越高 -> 检索结果"看起来是对的"

它不是语义模型（同义词无法匹配），但足以在没有模型、没有网络时验证
分块、入库、检索这条链路。两种向量器都暴露 ``signature`` 属性，写入索引的
manifest 后，检索时可以校验"建库用的向量器"和"查询用的向量器"是否一致。
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .registry import EMBEDDER_REGISTRY

# 配置日志
logger = logging.getLogger(__name__)


def apply_hf_mirror() -> str:
    """
    国内直连 huggingface.co 基本必超时，这里在下载模型前把 HF_ENDPOINT 指向镜像。

    已显式设置过 HF_ENDPOINT 的用户不会被覆盖；``HF_CONFIG["auto_mirror"] = False``
    可以整体关掉这个行为。
    """
    existing = os.environ.get("HF_ENDPOINT")
    if existing:
        return existing
    try:
        from config import HF_CONFIG
    except Exception:
        return ""
    if not HF_CONFIG.get("auto_mirror"):
        return ""
    endpoint = HF_CONFIG.get("endpoint") or "https://hf-mirror.com"
    os.environ["HF_ENDPOINT"] = endpoint
    return endpoint


def check_embedding_deps() -> str:
    """检查真实语义模型所需的依赖，返回缺失说明（空字符串表示都齐了）。"""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return "缺少 sentence-transformers（真实语义模型依赖它，会连带安装 torch）"
    return ""


class TextEmbedder:
    """基于 sentence-transformers 的语义向量化器。"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.model_name = model_name
        self.model = None
        self.embedding_dim = None

    @property
    def signature(self) -> str:
        """向量器指纹，用于校验索引与查询是否同源。"""
        return f"sentence-transformers:{self.model_name}"

    def load_model(self):
        """加载模型（首次调用会触发下载）。"""
        if self.model is None:
            mirror = apply_hf_mirror()
            if mirror:
                print(f"模型下载源: {mirror}（如需官方源请设置 HF_ENDPOINT 或关闭 auto_mirror）")
            try:
                from sentence_transformers import SentenceTransformer

                print(f"正在加载模型: {self.model_name}")
                self.model = SentenceTransformer(self.model_name)
                test_embedding = self.model.encode(["测试"])
                self.embedding_dim = len(test_embedding[0])
                print(f"模型加载成功，向量维度: {self.embedding_dim}")
            except ImportError as e:
                raise RuntimeError(
                    f"模型加载失败: {e}\n"
                    f"        当前解释器缺少 sentence-transformers。\n"
                    f"        当前解释器: {sys.executable}\n"
                    f"        安装: \"{sys.executable}\" -m pip install sentence-transformers\n"
                    f"        仅验证链路可改用: --mock"
                )
            except Exception as e:
                raise RuntimeError(f"模型加载失败: {e}")

    def embed_texts(self, texts: List[str]) -> List[Dict[str, Any]]:
        """批量向量化文本。"""
        if not texts:
            return []

        self.load_model()

        try:
            embeddings = self.model.encode(
                texts,
                show_progress_bar=True,
                normalize_embeddings=True,
            )

            results = []
            for text, embedding in zip(texts, embeddings):
                results.append(
                    {
                        "text": text,
                        "embedding": embedding.tolist(),
                        "dimension": len(embedding),
                    }
                )
            return results

        except Exception as e:
            raise RuntimeError(f"文本向量化失败: {e}")

    def embed_single(self, text: str, is_query: bool = False) -> Dict[str, Any]:
        """向量化单个文本（is_query 仅为接口对齐，本实现不使用）。"""
        results = self.embed_texts([text])
        return results[0] if results else None

    def describe(self) -> str:
        return f"sentence-transformers 向量器（{self.model_name}）"


class MockEmbedder:
    """
    确定性哈希向量器（测试模式专用）。

    参数:
        dimension: 向量维度，必须与建库时保持一致
        ngram_range: 字符 n-gram 范围，默认 (1, 3)
    """

    def __init__(self, dimension: int = 512, ngram_range: Tuple[int, int] = (1, 3)):
        self.dimension = int(dimension)
        self.ngram_range = (int(ngram_range[0]), int(ngram_range[1]))
        self.embedding_dim = self.dimension

    @property
    def signature(self) -> str:
        lo, hi = self.ngram_range
        return f"hashing-v2:{self.dimension}:{lo}-{hi}"

    def load_model(self):
        """哈希向量器无需加载模型，保留该方法以对齐接口。"""
        pass

    # -- 内部实现 ------------------------------------------------------- #
    def _ngrams(self, text: str) -> List[str]:
        """字符 n-gram + ASCII 单词，兼顾中英文。"""
        text = text.lower()
        lo, hi = self.ngram_range
        grams: List[str] = []

        for n in range(lo, hi + 1):
            if len(text) >= n:
                grams.extend(text[i : i + n] for i in range(len(text) - n + 1))

        # 独立的英文/数字词，避免被切碎后丢掉整体语义
        word: List[str] = []
        for ch in text + " ":
            if ch.isalnum() and not ("\u4e00" <= ch <= "\u9fff"):
                word.append(ch)
            else:
                if len(word) > 1:
                    grams.append("w:" + "".join(word))
                word = []
        return grams

    def _embed_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        grams = self._ngrams(text)
        if not grams:
            return vector

        counts: Dict[str, int] = {}
        for gram in grams:
            counts[gram] = counts.get(gram, 0) + 1

        for gram, count in counts.items():
            digest = hashlib.md5(gram.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            # 次线性词频，抑制高频字对相似度的主导
            vector[index] += sign * (1.0 + math.log(count))

        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector

    def embed_texts(self, texts: List[str]) -> List[Dict[str, Any]]:
        """批量生成确定性向量。"""
        results = []
        for text in texts:
            vector = self._embed_one(text or "")
            results.append(
                {
                    "text": text,
                    "embedding": vector.tolist(),
                    "dimension": self.dimension,
                }
            )
        return results

    def embed_single(self, text: str, is_query: bool = False) -> Dict[str, Any]:
        """单个文本向量化（is_query 仅为接口对齐，本实现不使用）。"""
        return {
            "text": text,
            "embedding": self._embed_one(text or "").tolist(),
            "dimension": self.dimension,
        }

    def describe(self) -> str:
        return f"哈希向量器（{self.dimension} 维，仅字面 n-gram 匹配，不懂同义词）"


class HashingEmbedder(MockEmbedder):
    """``MockEmbedder`` 的语义化别名，推荐在新代码中使用这个名字。"""


def _config_defaults() -> Dict[str, Any]:
    """从 config 读取默认值；读不到就退回内置默认，保证模块可独立使用。"""
    try:
        from config import (
            EMBEDDING_CONFIG, EMBEDDING_ENGINE, MOCK_EMBEDDING_DIM, ONNX_CONFIG,
        )

        return {
            "model_name": EMBEDDING_CONFIG.get("model_name", "BAAI/bge-small-zh-v1.5"),
            "dimension": MOCK_EMBEDDING_DIM,
            "engine": EMBEDDING_ENGINE,
            "onnx": dict(ONNX_CONFIG),
        }
    except Exception:
        return {
            "model_name": "BAAI/bge-small-zh-v1.5",
            "dimension": 512,
            "engine": "auto",
            "onnx": {},
        }


# ---------------------------------------------------------------------- #
# 能力注册（对应痛点 3.1：注册 / 版本 / 依赖的统一入口）
# ---------------------------------------------------------------------- #
def _onnx_probe(model_dir: Optional[str] = None) -> bool:
    """ONNX 光装依赖不够，模型文件也得在。"""
    from .onnx_embedding import OnnxEmbedder, DEFAULT_MODEL_DIR

    return not OnnxEmbedder(model_dir=model_dir or DEFAULT_MODEL_DIR).missing_files()


@EMBEDDER_REGISTRY.register(
    "mock",
    version="2.0",
    description="离线哈希向量器（零依赖，只做字面 n-gram 匹配，不懂同义词）",
    tags=("offline", "zero-dep"),
)
def _create_mock(dimension: Optional[int] = None, **_kwargs):
    return MockEmbedder(dimension=dimension or _config_defaults()["dimension"])


@EMBEDDER_REGISTRY.register(
    "st",
    version="1.0",
    requires=("sentence_transformers",),
    description="sentence-transformers（真实语义，需要 torch，约 2.5GB）",
    tags=("semantic", "heavy"),
)
def _create_st(model_name: Optional[str] = None, **_kwargs):
    return TextEmbedder(model_name=model_name or _config_defaults()["model_name"])


@EMBEDDER_REGISTRY.register(
    "onnx",
    version="1.0",
    requires=("onnxruntime", "tokenizers"),
    description="ONNX 轻量向量器（真实语义，约 150MB，不需要 torch）",
    tags=("semantic", "light"),
    probe=_onnx_probe,
)
def _create_onnx(model_dir: Optional[str] = None, **_kwargs):
    from .onnx_embedding import OnnxEmbedder, DEFAULT_MODEL_DIR

    defaults = _config_defaults()
    onnx_cfg = dict(defaults["onnx"]) if defaults["onnx"] else {}
    onnx_cfg.pop("model_dir", None)
    return OnnxEmbedder(
        model_dir=model_dir or defaults["onnx"].get("model_dir") or DEFAULT_MODEL_DIR,
        **{k: v for k, v in onnx_cfg.items() if k in
           ("max_length", "batch_size", "pooling", "query_instruction", "threads")},
    )


# auto 模式的优先顺序：轻量优先，重型兜底
AUTO_ENGINE_ORDER = ("onnx", "st")


def _engine_hint(engine: Optional[str] = None) -> str:
    """生成可操作的排查提示，而不是只报一句"不可用"。"""
    lines = []
    if engine:
        cap = EMBEDDER_REGISTRY.get(engine)
        if cap:
            missing = cap.missing_deps()
            if missing:
                lines.append(f"缺少依赖: {', '.join(missing)} -> pip install {' '.join(missing)}")
            elif cap.probe is not None:
                lines.append("依赖已装，但模型/配置未就绪 -> python download_model.py")
            lines.append(f"该引擎: {cap.description}（v{cap.version}）")
    else:
        lines.append("ONNX 与 sentence-transformers 都不可用")
        lines.append("  - ONNX: pip install onnxruntime tokenizers && python download_model.py")
        lines.append("  - sentence-transformers: pip install sentence-transformers（含 torch）")
    lines.append(f"已注册引擎: {', '.join(EMBEDDER_REGISTRY.names()) or '（无）'}")
    lines.append("零依赖兜底: --engine mock")
    return "\n        ".join(lines)


def get_embedder(
    use_mock: bool = False,
    model_name: Optional[str] = None,
    dimension: Optional[int] = None,
    engine: str = "auto",
    model_dir: Optional[str] = None,
):
    """
    按引擎创建向量器（门面）。

    能力本身由 ``EMBEDDER_REGISTRY`` 注册，本函数只负责"选哪个"：
        mock  离线哈希向量器（零依赖，字面匹配）
        onnx  onnxruntime + tokenizers 跑 BGE（轻量，推荐）
        st    sentence-transformers（需要 torch）
        auto  按 AUTO_ENGINE_ORDER 取第一个"真正就绪"的（依赖齐 + 模型在）

    ``use_mock=True`` 等价于 ``engine="mock"``，保留以兼容旧调用。
    """
    defaults = _config_defaults()
    dimension = dimension or defaults["dimension"]
    model_name = model_name or defaults["model_name"]

    if use_mock:
        engine = "mock"
    engine = (engine or "").lower().strip()
    if engine == "auto":
        engine = (defaults["engine"] or "auto").lower().strip()

    kwargs = {"model_name": model_name, "dimension": dimension, "model_dir": model_dir}

    # auto：逐个探测，第一个真正可用的胜出
    if engine == "auto":
        for name in AUTO_ENGINE_ORDER:
            if EMBEDDER_REGISTRY.is_ready(name, model_dir=model_dir):
                return EMBEDDER_REGISTRY.create(name, **kwargs)
        raise RuntimeError("没有可用的向量器。\n        " + _engine_hint())

    cap = EMBEDDER_REGISTRY.get(engine)
    if cap is None:
        raise ValueError(
            f"未知的 engine: {engine!r}，可选: {', '.join(EMBEDDER_REGISTRY.names())}"
            "（或 auto）"
        )
    if not cap.ready(model_dir=model_dir):
        raise RuntimeError(f"engine='{engine}' 环境未就绪。\n        " + _engine_hint(engine))

    return EMBEDDER_REGISTRY.create(engine, **kwargs)
