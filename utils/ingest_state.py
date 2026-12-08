"""
入库任务状态（Ingest State）

对应策划书痛点 3.2「Demo 到生产的长程可靠性衰减」的可验证信号：
  - 是否存在统一的任务状态记录
  - 失败后能否从中间步骤恢复而非全流程重跑
  - 线上失败能否通过 trace 定位到具体步骤

设计取舍：
  1. **按文件粒度记录**，而不是按块 —— 太重会拖慢小批量入库
  2. **用内容 hash 判断是否变更**，而不是修改时间 —— mtime 会被拷贝/解压改掉，不可靠
  3. **状态文件原子写入**（tmp + os.replace）—— 进程在写状态时被杀掉也不会留下半个 json
  4. 每次运行生成 `run_id` 作为 trace 线索，逐文件记录，失败可回溯到具体轮次

状态文件默认落在 `vector_db/ingest_state.json`，与向量库同目录，一起迁移。
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

STATE_VERSION = 1


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def file_hash(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """内容 SHA-256（前 16 位足够判断变更，且短、易读）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()[:16]


class IngestState:
    """入库任务状态：读、写、查询、标记。"""

    def __init__(
        self,
        path: str | Path,
        embedder_signature: Optional[str] = None,
        chunk_config: Optional[Dict[str, Any]] = None,
    ):
        self.path = Path(path)
        self.embedder_signature = embedder_signature
        self.chunk_config = chunk_config or {}
        self.data: Dict[str, Any] = {}
        self.run_id = ""

    # ------------------------------------------------------------------ #
    # 读写
    # ------------------------------------------------------------------ #
    def load(self) -> "IngestState":
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                # 状态文件损坏不该让整批处理失败：备份后重来
                backup = self.path.with_suffix(".corrupt.json")
                try:
                    os.replace(self.path, backup)
                except OSError:
                    pass
                self.data = {}
        if not self.data:
            self.data = {"version": STATE_VERSION, "files": {}}
        self.data.setdefault("files", {})
        return self

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["version"] = STATE_VERSION
        self.data["updated_at"] = now_iso()
        if self.embedder_signature:
            self.data["embedder_signature"] = self.embedder_signature
        if self.chunk_config:
            self.data["chunk_config"] = self.chunk_config

        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)  # 原子替换，半截状态不会留下

    def begin_run(self) -> str:
        """开始一轮处理，生成 run_id（trace 线索）。"""
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self.data["last_run"] = {"run_id": self.run_id, "started_at": now_iso()}
        return self.run_id

    # ------------------------------------------------------------------ #
    # 文件级状态
    # ------------------------------------------------------------------ #
    def entry(self, filename: str) -> Dict[str, Any]:
        return self.data["files"].get(filename, {})

    def is_done(self, filename: str, current_hash: str) -> bool:
        """已完成且内容未变 → 可以跳过。"""
        e = self.entry(filename)
        return bool(e.get("status") == "done" and e.get("hash") == current_hash)

    def mark_pending(self, filename: str, current_hash: str) -> None:
        e = self.data["files"].setdefault(filename, {})
        e.update({
            "hash": current_hash,
            "status": "pending",
            "attempts": 0,
            "last_run_id": self.run_id,
            "error": None,
        })

    def mark_started(self, filename: str, current_hash: str) -> None:
        e = self.data["files"].setdefault(filename, {})
        e.update({
            "hash": current_hash,
            "status": "running",
            "started_at": now_iso(),
            "last_run_id": self.run_id,
        })
        e["attempts"] = int(e.get("attempts", 0)) + 1

    def mark_done(self, filename: str, chunks: int, chars: int) -> None:
        e = self.data["files"].setdefault(filename, {})
        e.update({
            "status": "done",
            "chunks": int(chunks),
            "chars": int(chars),
            "finished_at": now_iso(),
            "error": None,
            "last_run_id": self.run_id,
        })

    def mark_failed(
        self,
        filename: str,
        error: str,
        kind: Optional[str] = None,
        retryable: Optional[bool] = None,
    ) -> None:
        """记录失败。kind / retryable 用于事后归因：是数据问题还是环境问题。"""
        e = self.data["files"].setdefault(filename, {})
        e.update({
            "status": "failed",
            "finished_at": now_iso(),
            "error": error[:500],
            "last_run_id": self.run_id,
        })
        if kind:
            e["error_kind"] = kind
        if retryable is not None:
            e["retryable"] = bool(retryable)

    # ------------------------------------------------------------------ #
    # 汇总
    # ------------------------------------------------------------------ #
    def summary(self) -> Dict[str, Any]:
        files = self.data.get("files", {})
        by_status: Dict[str, int] = {}
        for e in files.values():
            s = e.get("status", "unknown")
            by_status[s] = by_status.get(s, 0) + 1
        return {
            "run_id": self.run_id,
            "total": len(files),
            "by_status": by_status,
            "updated_at": self.data.get("updated_at"),
        }

    def failed_files(self) -> List[str]:
        return [name for name, e in self.data.get("files", {}).items()
                if e.get("status") == "failed"]

    def describe(self) -> str:
        s = self.summary()
        parts = " / ".join(f"{k} {v}" for k, v in sorted(s["by_status"].items()))
        return f"任务状态 {s['total']} 个文件（{parts or '空'}），run_id={s['run_id'] or '-'}"
