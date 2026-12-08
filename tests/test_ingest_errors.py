"""
入库失败分派与回滚自测

覆盖三件事：
  1. classify 能把异常正确归类，并给出「是否值得重试」
  2. 入库中途失败时能回滚已写入的块（一个文件要么全进、要么不留痕）
  3. 失败类型会写进任务状态，便于事后归因

用法:
  python tests/test_ingest_errors.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.ingest_errors import IngestError, ErrorKind, classify, describe  # noqa: E402
from utils.ingest_state import IngestState  # noqa: E402
from utils.vector_store import VectorStore  # noqa: E402
import ingest as ingest_mod  # noqa: E402  （复用真实的 process_one）


# ---------------------------------------------------------------------- #
# 测试替身
# ---------------------------------------------------------------------- #
class FakeParser:
    def __init__(self, text: str = "测试文档内容" * 30, raise_exc=None):
        self.text = text
        self.raise_exc = raise_exc

    def parse_file(self, path):
        if self.raise_exc:
            raise self.raise_exc
        return {"text": self.text, "metadata": {}, "format": "txt",
                "original_length": len(self.text)}


class FakeCleaner:
    def clean(self, text):
        return {"text": text}


class FakeNormalizer:
    def process(self, text):
        return {"text": text}


class FakeChunker:
    """固定切 3 块，便于测分批与回滚。"""
    def __init__(self, n: int = 3):
        self.n = n

    def chunk(self, text, metadata=None):
        return [{"text": f"第{i}块内容"} for i in range(self.n)]


class FakeEmbedder:
    def embed_texts(self, texts):
        return [{"embedding": [1.0, 0.0, 0.0]} for _ in texts]


class FlakyStore:
    """前 fail_at-1 批正常，第 fail_at 批返回错误；记录删除调用。"""

    def __init__(self, real, fail_at: int = 2):
        self.real = real
        self.fail_at = fail_at
        self.calls = 0
        self.deleted = []

    def add_documents(self, texts, vectors, metas, ids):
        self.calls += 1
        if self.calls == self.fail_at:
            return {"error": "模拟写入失败（测试用）"}
        return self.real.add_documents(texts, vectors, metas, ids)

    def delete_documents(self, ids, save=True):
        ids = list(ids)
        self.deleted.extend(ids)
        return self.real.delete_documents(ids, save=save)

    def count(self):
        return self.real.count()


def main() -> int:
    print("入库失败分派与回滚自测")

    # 1) 分类
    cases = [
        (IngestError(ErrorKind.EMPTY, "文档内容为空"), ErrorKind.EMPTY, False),
        (IngestError(ErrorKind.PARSE, "解析失败"), ErrorKind.PARSE, False),
        (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"), ErrorKind.PARSE, False),
        (ValueError("分块后无有效内容"), ErrorKind.EMPTY, False),
        (ValueError("向量化失败: OOM"), ErrorKind.EMBED, True),
        (RuntimeError("入库失败: 索引只读"), ErrorKind.STORE, True),
        (OSError("磁盘空间不足"), ErrorKind.STORE, True),
        (KeyError("奇怪的问题"), ErrorKind.UNKNOWN, True),
    ]
    for exc, want_kind, want_retry in cases:
        kind, retry = classify(exc)
        assert kind == want_kind, f"{exc!r} -> {kind}, 期望 {want_kind}"
        assert retry == want_retry, f"{exc!r} retryable={retry}, 期望 {want_retry}"
    print(f"  [OK] 分类正确：{len(cases)} 种异常，含解析/内容/向量化/入库/未知")

    # 2) 回滚：第 2 批失败 -> 第 1 批已写入的块要被删掉
    tmp = Path(tempfile.mkdtemp(prefix="ingest_err_test_"))
    db = VectorStore(collection_name="rollback_kb", persist_directory=str(tmp / "db"),
                     backend="numpy", embedder_signature="test")
    flaky = FlakyStore(db, fail_at=2)

    try:
        ingest_mod.process_one(
            Path("dummy.txt"), FakeParser(), FakeCleaner(), FakeNormalizer(),
            FakeChunker(n=3), FakeEmbedder(), flaky, batch_size=1,
        )
    except IngestError as e:
        assert e.kind == ErrorKind.STORE and e.retryable, e.to_dict()
    else:
        raise AssertionError("分批写入失败但未抛 IngestError")

    assert flaky.deleted == ["dummy_chunk_0"], f"回滚的 id 不对: {flaky.deleted}"
    assert db.count() == 0, f"回滚后库应清空，实际剩 {db.count()} 条"
    print(f"  [OK] 中途失败回滚：删除 {flaky.deleted}，库内剩余 {db.count()} 条")

    # 3) 全部成功时不该有删除动作
    db2 = VectorStore(collection_name="ok_kb", persist_directory=str(tmp / "db2"),
                      backend="numpy", embedder_signature="test")
    ok_store = FlakyStore(db2, fail_at=99)
    info = ingest_mod.process_one(
        Path("dummy.txt"), FakeParser(), FakeCleaner(), FakeNormalizer(),
        FakeChunker(n=3), FakeEmbedder(), ok_store, batch_size=2,
    )
    assert info["chunks"] == 3 and info["batches"] == 2
    assert db2.count() == 3 and ok_store.deleted == []
    print(f"  [OK] 正常路径：{info['batches']} 批写入 3 块，无回滚")

    # 4) 解析失败：直接判 PARSE 且不重试
    try:
        ingest_mod.process_one(
            Path("bad.txt"), FakeParser(raise_exc=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "x")),
            FakeCleaner(), FakeNormalizer(), FakeChunker(), FakeEmbedder(), ok_store,
        )
    except IngestError as e:
        assert e.kind == ErrorKind.PARSE and not e.retryable
        assert e.to_dict()["advice"]
    else:
        raise AssertionError("解析失败未抛 IngestError")
    print("  [OK] 解析失败归为 parse/不重试，并给出处置建议")

    # 5) 内容为空：归为 empty，同样不重试
    try:
        ingest_mod.process_one(
            Path("empty.txt"), FakeParser(text="   "), FakeCleaner(), FakeNormalizer(),
            FakeChunker(), FakeEmbedder(), ok_store,
        )
    except IngestError as e:
        assert e.kind == ErrorKind.EMPTY and not e.retryable
    else:
        raise AssertionError("空内容未抛 IngestError")
    print("  [OK] 空内容归为 empty/不重试")

    # 6) 失败类型写进任务状态，可事后归因
    st = IngestState(tmp / "state.json").load()
    st.begin_run()
    err = IngestError(ErrorKind.STORE, "入库失败: 测试")
    st.mark_failed("x.txt", describe(err), kind=err.kind.value, retryable=err.retryable)
    entry = st.entry("x.txt")
    assert entry["status"] == "failed"
    assert entry["error_kind"] == "store" and entry["retryable"] is True
    assert "可重试" in entry["error"]
    print(f"  [OK] 状态记录失败类型: kind={entry['error_kind']}, retryable={entry['retryable']}")

    print("\n全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
