"""
操作审计自测

验证 audit 模块的核心契约：
  - 记录能写入并读回
  - 审计失败不阻断业务（写不进去也不能抛）
  - AUDIT_DISABLE=1 可关闭（批量测试时用）
  - 坏行不影响其他记录读取
  - VectorStore.reset / delete 会自动留痕

用法:
  python tests/test_audit.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

tmp = Path(tempfile.mkdtemp(prefix="audit_test_"))
os.environ["AUDIT_FILE"] = str(tmp / "audit.jsonl")
os.environ.pop("AUDIT_DISABLE", None)

from utils import audit, VectorStore  # noqa: E402


def main() -> int:
    print("审计日志自测")

    # 1) 写入与读回
    rec = audit.log("reset", target="kb", detail="清空 7 条", backend="faiss", count=7)
    assert rec is not None and rec["action"] == "reset"
    assert rec["actor"], "执行者不应为空"
    tail = audit.tail(1)
    assert len(tail) == 1 and tail[0]["target"] == "kb"
    assert tail[0]["count"] == 7
    print(f"  [OK] 写入并读回（actor={rec['actor']}）")

    # 2) 统计
    audit.log("delete", target="kb", detail="删除 2 条", ids=["a", "b"])
    s = audit.summary()
    assert s["total"] == 2
    assert s["by_action"] == {"reset": 1, "delete": 1}, s["by_action"]
    print(f"  [OK] summary 统计（{s['by_action']}）")

    # 3) AUDIT_DISABLE 可关闭
    os.environ["AUDIT_DISABLE"] = "1"
    assert audit.log("export", target="x") is None
    assert audit.summary()["total"] == 2, "关闭状态下不应新增记录"
    os.environ.pop("AUDIT_DISABLE")
    print("  [OK] AUDIT_DISABLE=1 可关闭")

    # 4) 写不进去也不能抛（审计是旁路）
    old = os.environ["AUDIT_FILE"]
    os.environ["AUDIT_FILE"] = str(tmp / "no_such_dir" / "\0bad" / "a.jsonl")
    assert audit.log("reset", target="boom") is None, "写失败应返回 None 而非抛异常"
    os.environ["AUDIT_FILE"] = old
    print("  [OK] 写失败返回 None，不阻断主流程")

    # 5) 坏行跳过，不影响其他记录
    path = Path(os.environ["AUDIT_FILE"])
    with open(path, "a", encoding="utf-8") as f:
        f.write("{ 这不是合法 json\n")
    assert len(audit.tail(10)) == 2, "坏行应被跳过"
    print("  [OK] 坏行被跳过，其余记录可读")

    # 6) 超长字段被截断
    rec = audit.log("delete", target="kb", ids=[f"id_{i}" for i in range(100)])
    assert isinstance(rec["ids"], list) and len(rec["ids"]) <= 21, rec["ids"]
    print(f"  [OK] 超长 id 列表被截断为 {len(rec['ids'])} 项")

    # 7) VectorStore 破坏性操作自动留痕
    before = audit.summary()["total"]
    store = VectorStore(
        collection_name="audit_kb", persist_directory=str(tmp / "db"),
        backend="numpy", embedder_signature="test",
    )
    store.add_documents(
        ["一", "二"], [[1.0, 0.0], [0.0, 1.0]],
        [{"source": "t"}], ["d1", "d2"],
    )
    store.delete_documents(["d1"])
    store.reset()
    after = audit.summary()
    assert after["total"] == before + 2, f"应新增 delete + reset 两条，实际 {after['total'] - before}"
    actions = [r["action"] for r in audit.tail(2)]
    assert actions == ["delete", "reset"], actions
    print(f"  [OK] VectorStore.delete/reset 自动留痕（{actions}）")

    print("\n全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
