"""
操作审计（审计日志）

对应策划书痛点 3.7「企业级合规与行为风险」的四项约束：
  权限校验 / 操作留痕 / 可回滚 / 敏感动作人工确认

这个模块负责其中的**操作留痕**：凡是对知识库有破坏性的动作（清空、删除），
都往 `vector_db/audit.jsonl` 追加一条记录，包含时间、动作、目标、影响范围、执行者、结果。

设计原则：
  1. **审计失败不能阻断业务** —— 写日志抛错就吞掉，向量库该删还得删；
     把审计做成强依赖会让"日志盘满"变成"服务不可用"
  2. **追加写**，单行一条 JSON —— 崩溃最多丢最后一行，不会毁掉整个文件
  3. **可关闭** —— 设置环境变量 `AUDIT_DISABLE=1`（比如批量测试时）

用法：
    from utils import audit

    audit.log("reset", target="knowledge_base", detail="清空 7 条")
    audit.tail(5)      # 最近 5 条
    audit.summary()    # 各动作计数
"""
from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

_DEFAULT_DIR = Path(__file__).resolve().parent.parent / "vector_db"
AUDIT_FILENAME = "audit.jsonl"
_MAX_FIELD_LEN = 500


def _audit_path() -> Path:
    """审计文件位置跟随向量库目录（可用 AUDIT_FILE 覆盖）。"""
    override = os.environ.get("AUDIT_FILE")
    if override:
        return Path(override)
    try:
        from config import VECTOR_DB_DIR

        return Path(VECTOR_DB_DIR) / AUDIT_FILENAME
    except Exception:
        return _DEFAULT_DIR / AUDIT_FILENAME


def _clip(value: Any) -> Any:
    """截断过长字段，避免一条记录被大 id 列表撑爆。"""
    if isinstance(value, str) and len(value) > _MAX_FIELD_LEN:
        return value[:_MAX_FIELD_LEN] + "…"
    if isinstance(value, (list, tuple)) and len(value) > 20:
        return list(value[:20]) + [f"…共 {len(value)} 项"]
    return value


def log(
    action: str,
    target: str = "",
    detail: Optional[str] = None,
    actor: Optional[str] = None,
    result: str = "ok",
    **extra: Any,
) -> Optional[Dict[str, Any]]:
    """
    追加一条审计记录。返回记录本身；写失败返回 None（不影响调用方）。

    参数:
        action  动作名，建议用动词：reset / delete / rebuild / export ...
        target  操作对象，通常是集合名或文件路径
        detail  人类可读的影响范围描述
        actor   执行者，默认取系统用户名
        result  ok / failed / partial
        extra   结构化附加字段（count、backend、run_id 等）
    """
    if os.environ.get("AUDIT_DISABLE") == "1":
        return None

    record: Dict[str, Any] = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "action": action,
        "target": target,
        "detail": detail,
        "actor": actor or os.environ.get("USERNAME") or os.environ.get("USER") or "cli",
        "result": result,
    }
    for k, v in extra.items():
        record[k] = _clip(v)

    try:
        path = _audit_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
    except Exception:
        # 审计是旁路，绝不因为写日志失败让主流程失败
        return None


def tail(n: int = 10) -> List[Dict[str, Any]]:
    """读最近 n 条审计记录（文件不存在或格式损坏时跳过坏行）。"""
    path = _audit_path()
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out: List[Dict[str, Any]] = []
    for line in lines[-max(1, n):]:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def summary() -> Dict[str, Any]:
    """按动作统计历史记录，供"操作看板"用。"""
    path = _audit_path()
    if not path.exists():
        return {"total": 0, "by_action": {}, "path": str(path)}

    counts: Counter = Counter()
    total = 0
    last_ts = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        total += 1
        counts[rec.get("action", "unknown")] += 1
        last_ts = rec.get("ts") or last_ts

    return {
        "total": total,
        "by_action": dict(counts),
        "last_ts": last_ts,
        "path": str(path),
    }


def render(n: int = 10) -> str:
    """生成终端展示用的审计摘要。"""
    s = summary()
    if not s["total"]:
        return f"审计日志为空（{s['path']}）"
    lines = [f"审计日志: {s['total']} 条  最近 {s.get('last_ts', '-')}  路径 {s['path']}"]
    actions = ", ".join(f"{k}={v}" for k, v in sorted(s["by_action"].items()))
    lines.append(f"按动作: {actions}")
    recent = tail(n)
    if recent:
        lines.append(f"最近 {len(recent)} 条:")
        for r in recent:
            detail = r.get("detail") or ""
            lines.append(
                f"  {r.get('ts', ''):<20} {r.get('action', ''):<8} "
                f"{r.get('target', ''):<20} {detail}"
            )
    return "\n".join(lines)
