"""
分层上下文自测

覆盖：
  1. 全局约束在任何预算下都不会被裁掉
  2. 预算不足时优先牺牲 L3 证据，而不是约束或当前步骤
  3. 阶段切换后约束依然保留（跨轮次约束保持）
  4. 约束本身超预算时明确报错，不静默丢弃
  5. 分层 token 统计可供观测

用法:
  python tests/test_context_layers.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.context_layers import LayeredContext  # noqa: E402
from utils.context_budget import estimate_tokens  # noqa: E402


def hit(text: str, score: float = 0.9) -> dict:
    return {"id": "x", "text": text, "metadata": {"source": "f.txt"},
            "score": score, "distance": 1 - score}


EVIDENCE = [
    hit("向量数据库是一种专门用于存储、管理和查询高维向量数据的数据库系统，" * 2, 0.92),
    hit("数据预处理包括清洗、标准化、脱敏与分块四个主要环节，" * 2, 0.85),
    hit("大语言模型通过在大规模文本上预训练学习语言的统计规律，" * 2, 0.71),
]

CONSTRAINT = "所有数字必须来自系统计算结果，不得编造"


def main() -> int:
    print("分层上下文自测")

    # 1) 基础构建：三层齐全，约束原文出现
    ctx = LayeredContext(token_budget=2000)
    ctx.set_task("分析销售数据并给出异常点", completed=["已加载表格"])
    ctx.add_constraints(CONSTRAINT, "不确定时明确说明假设")
    ctx.set_step("识别异常点")
    ctx.add_evidence(EVIDENCE)
    built = ctx.build()

    assert CONSTRAINT in built["context"], "约束未出现在上下文里"
    assert "不确定时明确说明假设" in built["context"]
    assert "【当前步骤】" in built["context"]
    assert built["layers"]["L1"] > 0 and built["layers"]["L2"] > 0 and built["layers"]["L3"] > 0
    assert built["used_tokens"] <= built["budget"]
    print(f"  [OK] 三层齐全：{ctx.describe(built)}")

    # 2) 预算紧缩：先砍证据，约束与当前步骤必须保住
    tight = LayeredContext(token_budget=200)
    tight.set_task("分析销售数据", completed=["已加载表格"])
    tight.add_constraints(CONSTRAINT, "不确定时明确说明假设")
    tight.set_step("识别异常点")
    tight.add_evidence(EVIDENCE)
    t = tight.build()

    assert CONSTRAINT in t["context"], "预算紧张时约束被裁掉了 —— 这是最不能接受的情况"
    assert "【当前步骤】" in t["context"]
    assert t["evidence_dropped"] + t["evidence_truncated"] > 0, "预算不足却没有任何证据被牺牲"
    assert t["layers"]["L1"] + t["layers"]["L2"] + t["layers"]["L3"] <= t["budget"]
    print(f"  [OK] 预算紧张时先砍证据：{tight.describe(t)}")

    # 3) 跨轮次约束保持：切换阶段、清空证据后重建，约束仍在
    ctx.set_step("生成结论")
    ctx.reset_evidence()
    ctx.add_evidence([hit("异常点出现在三季度，环比增长 142.6%。", 0.95)])
    built2 = ctx.build()
    assert CONSTRAINT in built2["context"], "阶段切换后约束丢失"
    assert "【当前步骤】生成结论" in built2["context"]
    assert "识别异常点" not in built2["context"], "旧的当前步骤未被替换"
    assert "142.6" in built2["context"], "新证据未进入上下文"
    print("  [OK] 跨轮次约束保持，阶段切换后只更新 L2/L3")

    # 4) 约束去重
    ctx.add_constraints(CONSTRAINT, "  ", "")
    dup = ctx.build()
    assert dup["constraints"].count(CONSTRAINT) == 1, "约束未去重"
    print(f"  [OK] 约束去重，当前 {len(dup['constraints'])} 条")

    # 5) 约束本身超预算 -> 明确报错，绝不静默丢弃
    too_small = LayeredContext(token_budget=10)
    too_small.add_constraints(CONSTRAINT * 3)
    try:
        too_small.build()
    except ValueError as e:
        assert "超过预算" in str(e)
    else:
        raise AssertionError("约束超预算时应报错")
    print("  [OK] 约束超预算时明确报错，不静默丢弃")

    # 6) 只填约束、不填证据，也能构建
    minimal = LayeredContext(token_budget=500)
    minimal.add_constraints("必须用中文回答")
    m = minimal.build()
    assert "必须用中文回答" in m["context"]
    assert m["layers"]["L2"] == 0 and m["layers"]["L3"] == 0
    print("  [OK] 最小构建（仅约束）正常")

    # 7) 非法预算
    try:
        LayeredContext(token_budget=0)
    except ValueError:
        pass
    else:
        raise AssertionError("token_budget=0 应抛 ValueError")
    print("  [OK] 非法预算被拒绝")

    # 8) 约束 token 单独可度量（证明它没被计入证据预算）
    assert estimate_tokens(CONSTRAINT) > 0
    assert built["layers"]["L1"] >= estimate_tokens(CONSTRAINT)
    print("  [OK] L1 token 单独度量，约束占用可观测")

    print("\n全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
