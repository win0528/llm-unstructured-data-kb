"""
上下文预算（Context Budget）

对应策划书痛点 3.3「上下文成本与推理稳定性」与方案 B「渐进式上下文」：
检索结果不是塞得越多越好 —— token 成本随轮次上升，无关片段还会稀释关键约束。
这里把「塞多少上下文」变成可度量、可配置、可审计的工程变量。

设计要点：
  1. 按相关性从高到低装填，装不下就截断或丢弃，**不整段硬塞**
  2. 每次装填都返回 used / budget / dropped / truncated，可写日志、可做看板
  3. token 计数可注入（有精确 tokenizer 就传进来，没有就走启发式估算）

典型用法：
    from utils import pack_hits, estimate_tokens

    hits = store.search(emb, n_results=10)
    packed = pack_hits(hits, token_budget=2000)
    print(packed["used_tokens"], packed["dropped"])
    prompt_context = packed["context"]
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

# 中日韩统一表意文字（含扩展 A 区）
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

# 中文约 1 token/字（BERT 中文词表基本按字切）；
# 英文标点/字母约 4 字符一个 token，取 0.28 留一点余量。
_CJK_PER_CHAR = 1.0
_OTHER_PER_CHAR = 0.28


def estimate_tokens(text: str) -> int:
    """
    粗估 token 数（不依赖模型）。

    精度足够做预算控制；若要精确，给 ``pack_hits`` 传 ``count_tokens=``
    一个基于真实 tokenizer 的计数器。
    """
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return max(1, int(cjk * _CJK_PER_CHAR + other * _OTHER_PER_CHAR))


def pack_hits(
    hits: List[Dict[str, Any]],
    token_budget: int,
    count_tokens: Optional[Callable[[str], int]] = None,
    min_piece_tokens: int = 24,
    separator: str = "\n\n",
) -> Dict[str, Any]:
    """
    按 token 预算装填检索结果。

    参数:
        hits:              ``VectorStore.search`` 的返回，按相关性降序
        token_budget:      本次上下文允许的 token 上限
        count_tokens:      自定义计数器（默认用启发式 ``estimate_tokens``）
        min_piece_tokens:  剩余预算低于该值时不再截断装入，直接丢弃
        separator:         片段拼接符

    返回:
        items       实际装入的片段（含 ``token_cost``、``truncated`` 标记）
        texts       装入片段的文本列表
        context     拼好的上下文字符串，可直接喂给模型
        used_tokens / budget / kept / dropped / truncated / utilization
    """
    if token_budget <= 0:
        raise ValueError("token_budget 必须为正数")

    counter = count_tokens or estimate_tokens
    items: List[Dict[str, Any]] = []
    used = 0
    dropped = 0
    truncated = 0

    for hit in hits:
        text = hit.get("text") or ""
        cost = counter(text)
        if cost <= 0:
            continue

        if used + cost <= token_budget:
            items.append({**hit, "text": text, "token_cost": cost, "truncated": False})
            used += cost
            continue

        remain = token_budget - used
        if remain < min_piece_tokens:
            dropped += 1
            continue

        # 按剩余预算等比截断，保留开头（开头通常是定义句，信息密度最高）
        ratio = remain / cost
        cut = max(1, int(len(text) * ratio * 0.92))
        if cut < 8:
            dropped += 1
            continue
        items.append({
            **hit,
            "text": text[:cut].rstrip() + "…",
            "token_cost": remain,
            "truncated": True,
        })
        used += remain
        truncated += 1

    return {
        "items": items,
        "texts": [it["text"] for it in items],
        "context": separator.join(it["text"] for it in items),
        "used_tokens": used,
        "budget": token_budget,
        "kept": len(items),
        "dropped": dropped,
        "truncated": truncated,
        "utilization": round(used / token_budget, 4),
    }


def describe_packing(packed: Dict[str, Any]) -> str:
    """生成一行可写日志 / 上看板的成本摘要。"""
    return (
        f"上下文 {packed['kept']} 段 / {packed['used_tokens']:,} tokens"
        f"（预算 {packed['budget']:,}，利用率 {packed['utilization']:.0%}"
        f"{'，截断 %d 段' % packed['truncated'] if packed['truncated'] else ''}"
        f"{'，丢弃 %d 段' % packed['dropped'] if packed['dropped'] else ''}）"
    )
