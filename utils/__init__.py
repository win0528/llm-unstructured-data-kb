"""
工具模块
包含文档解析、文本清洗、分块、向量化、向量存储、质量统计等功能
"""

from .parser import DocumentParser
from .registry import EMBEDDER_REGISTRY, Registry, Capability
from . import audit
from .clean import TextCleaner, TextNormalizer, LanguageDetector, TextQualityScorer
from .chunker import TextChunker
from .embedding import (
    TextEmbedder, MockEmbedder, HashingEmbedder, get_embedder,
    apply_hf_mirror, check_embedding_deps,
)
from .onnx_embedding import OnnxEmbedder
from .vector_store import VectorStore
from .context_budget import estimate_tokens, pack_hits, describe_packing
from .context_layers import LayeredContext
from .ingest_errors import IngestError, ErrorKind, classify, ADVICE
from .quality import QualityStats
from .elements import (
    ElementType, Element, Title, Heading, Paragraph, 
    ListItem, Table, CodeBlock, SensitiveInfo, ElementList
)

__all__ = [
    'DocumentParser',
    'EMBEDDER_REGISTRY',
    'Registry',
    'Capability',
    'audit',
    'TextCleaner',
    'TextNormalizer',
    'LanguageDetector',
    'TextQualityScorer',
    'TextChunker',
    'TextEmbedder',
    'MockEmbedder',
    'HashingEmbedder',
    'OnnxEmbedder',
    'get_embedder',
    'apply_hf_mirror',
    'check_embedding_deps',
    'VectorStore',
    'estimate_tokens',
    'pack_hits',
    'describe_packing',
    'LayeredContext',
    'IngestError',
    'ErrorKind',
    'classify',
    'ADVICE',
    'QualityStats',
    # 文档元素模型
    'ElementType',
    'Element',
    'Title',
    'Heading',
    'Paragraph',
    'ListItem',
    'Table',
    'CodeBlock',
    'SensitiveInfo',
    'ElementList',
]
