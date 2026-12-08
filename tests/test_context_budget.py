"""
上下文预算自测

验证 pack_hits 的预算约束与成本口径：
  - token 估算对中英文都合理
  - 预算充足时全部装入
  - 预算不足时截断或丢弃，且 used_tokens 绝不超过 budget
  - 空输入、非法预算的处理

用法:
  python tests/test_context_budget.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils import estimate_tokens, pack_hits, describe_packing  # noqa: E402


def make_hit(text: str, score: float = 0.9) -> dict:
    return {"id": "x", "text": text, "metadata": {"source": "f.txt"}, "score": score,
            "distance": 1 - score}


def main() -> int:
    print("上下文预算自测")

    # 1) token 估算
    zh = estimate_tokens("向量数据库是一种专门用于存储和管理向量数据的系统")
    en = estimate_tokens("vector database stores embeddings")
    assert zh >= 20, zh
    assert 5 <= en <= 15, en
    assert estimate_tokens("") == 0
    print(f"  [OK] token 估算：中文 {zh} / 英文 {en}")

    # 2) 预算充足 -> 全部装入
    hits = [make_hit("第一段内容" * 5), make_hit("第二段内容" * 5), make_hit("第三段内容" * 5)]
    total = sum(estimate_tokens(h["text"]) for h in hits)
    packed = pack_hits(hits, total + 10)
    assert packed["kept"] == 3 and packed["dropped"] == 0 and packed["truncated"] == 0, packed
    assert packed["used_tokens"] <= packed["budget"]
    print(f"  [OK] 预算充足：装入 {packed['kept']} 段 / {packed['used_tokens']} tokens")

    # 3) 预算不足 -> 截断或丢弃，且不超预算（这是最关键的不变式）
    tight = pack_hits(hits, 40)
    assert tight["used_tokens"] <= 40, tight["used_tokens"]
    assert tight["dropped"] + tight["truncated"] > 0
    assert len(tight["context"]) > 0
    print(f"  [OK] 预算紧张：{describe_packing(tight)}")

    # 4) 多个预算档位都不能超
    for budget in (30, 60, 120, 240):
        p = pack_hits(hits, budget)
        assert p["used_tokens"] <= budget, f"budget={budget} used={p['used_tokens']}"
    print("  [OK] 30/60/120/240 四档预算均未超限")

    # 5) 空输入 / 非法预算
    empty = pack_hits([], 100)
    assert empty["kept"] == 0 and empty["context"] == "" and empty["used_tokens"] == 0
    try:
        pack_hits(hits, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("token_budget=0 应抛 ValueError")
    print("  [OK] 空输入与非法预算处理正确")

    # 6) 相关性顺序必须保留（不能因为装填打乱排序）
    ordered = pack_hits(hits, 300)
    scores = [it["score"] for it in ordered["items"]]
    assert scores == sorted(scores, reverse=True), scores
    print("  [OK] 装填后仍按相关性降序")

    print("\n全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
