"""
入库任务状态自测

覆盖 IngestState 的核心不变式：
  - 内容 hash 稳定、能识别变更
  - is_done 的判定口径（已完成 + 内容未变才跳过）
  - 状态流转 pending -> running -> done/failed
  - 原子写入（不留 .tmp，不产生半截 json）
  - 状态文件损坏时能备份重建，不阻断整批处理

用法:
  python tests/test_ingest_state.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.ingest_state import IngestState, file_hash  # noqa: E402


def main() -> int:
    print("IngestState 自测")
    tmp = Path(tempfile.mkdtemp(prefix="ingest_state_test_"))

    # 1) 内容 hash：同内容稳定，改一个字就变
    a = tmp / "a.txt"
    a.write_text("第一版内容", encoding="utf-8")
    h1 = file_hash(a)
    assert h1 == file_hash(a), "同一文件两次 hash 不一致"
    a.write_text("第二版内容", encoding="utf-8")
    assert file_hash(a) != h1, "内容变了 hash 没变"
    print(f"  [OK] 内容 hash 稳定且能识别变更（{h1} -> {file_hash(a)}）")

    # 2) is_done 判定：已完成 + 内容未变才跳过
    state_path = tmp / "state.json"
    s = IngestState(state_path).load()
    s.begin_run()
    cur = file_hash(a)
    assert not s.is_done("a.txt", cur), "从未处理过却判定为已完成"

    s.mark_started("a.txt", cur)
    assert not s.is_done("a.txt", cur), "running 状态不该算已完成"
    s.mark_done("a.txt", chunks=2, chars=100)
    assert s.is_done("a.txt", cur), "已完成且内容未变却未跳过"
    assert not s.is_done("a.txt", "deadbeef"), "内容已变却仍判定为跳过"
    print("  [OK] is_done：仅「已完成 + 内容未变」才跳过")

    # 3) 状态流转与计数
    s.mark_started("b.txt", "h2")
    s.mark_failed("b.txt", "ValueError: 文档内容为空")
    assert s.entry("b.txt")["status"] == "failed"
    assert s.entry("b.txt")["attempts"] == 1
    s.mark_started("b.txt", "h2")
    assert s.entry("b.txt")["attempts"] == 2, "重试次数没累加"
    s.mark_done("b.txt", chunks=1, chars=10)
    assert s.entry("b.txt")["error"] is None, "成功后未清空错误"
    assert s.failed_files() == []
    print("  [OK] 状态流转 pending→running→failed→done，attempts 累加、成功清错")

    # 4) 原子写入：保存后不留 .tmp，且能重新读回
    s.save()
    assert state_path.exists()
    assert not state_path.with_suffix(".tmp").exists(), "残留 .tmp"
    reloaded = IngestState(state_path).load()
    assert reloaded.entry("a.txt")["status"] == "done"
    assert reloaded.entry("a.txt")["chunks"] == 2
    print("  [OK] 原子写入，保存后可正常读回")

    # 5) 状态文件损坏 -> 备份并重建，不抛异常
    state_path.write_text("{ 这不是合法 json", encoding="utf-8")
    recovered = IngestState(state_path).load()
    assert recovered.data["files"] == {}, "损坏后应重建为空状态"
    assert state_path.with_suffix(".corrupt.json").exists(), "损坏文件未备份"
    print("  [OK] 状态文件损坏时自动备份重建")

    # 6) summary / describe 不炸
    recovered.begin_run()
    recovered.mark_started("c.txt", "h3")
    recovered.mark_done("c.txt", 1, 10)
    summary = recovered.summary()
    assert summary["total"] == 1 and summary["by_status"].get("done") == 1
    assert "run_id" in summary
    recovered.save()  # 损坏恢复后是在内存里重建的，要落盘才有文件
    print(f"  [OK] summary / describe: {recovered.describe()}")

    # 7) 落盘内容可被外部工具读（避免写成非标准 json）
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    assert raw["version"] == 1 and "files" in raw
    print("  [OK] 状态文件是标准 JSON，可供外部审计")

    print("\n全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
