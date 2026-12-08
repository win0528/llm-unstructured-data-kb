"""
分层上下文（L1 / L2 / L3）

对应策划书痛点 3.3「按任务阶段动态加载上下文」与「长任务后期约束遗忘」。

三层职责：
  L1 任务层  目标、全局约束、已完成步骤摘要   —— 常驻，**约束永不参与裁剪**
  L2 步骤层  当前阶段要做的事                —— 随阶段切换
  L3 证据层  检索到的原始片段                —— 预算不足时优先牺牲

为什么不能把所有东西塞进一个池子按相关性排：
约束和证据混在一起时，预算一紧，最该保留的"不能编造数字""必须中文回答"这类全局约束
会被当成低相关片段裁掉 —— 这就是长任务跑到后期开始"忘记"早期要求的原因。
这里把约束单独存放、每轮构建必然注入，并保证它优先占用预算。

预算分配顺序：L1（含约束）> L2 > L3。

用法：
    ctx = LayeredContext(token_budget=2000)
    ctx.set_task("分析销售数据并给出异常点", completed=["已加载表格"])
    ctx.add_constraints("所有数字必须来自计算结果", "不确定时说明假设")
    ctx.set_step("识别异常点")
    ctx.add_evidence(hits)          # VectorStore.search 的结果
    built = ctx.build()
    prompt_context = built["context"]
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from .context_budget import estimate_tokens, pack_hits


class LayeredContext:
    """按层组装上下文，保证全局约束不被预算裁掉。"""

    def __init__(self, token_budget: int, count_tokens: Optional[Callable[[str], int]] = None):
        if token_budget <= 0:
            raise ValueError("token_budget 必须为正数")
        self.budget = token_budget
        self.count = count_tokens or estimate_tokens
        self.goal = ""
        self.constraints: List[str] = []
        self.completed: List[str] = []
        self.step = ""
        self.evidence: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ #
    # 填充
    # ------------------------------------------------------------------ #
    def set_task(self, goal: str, completed: Optional[List[str]] = None) -> "LayeredContext":
        self.goal = (goal or "").strip()
        if completed is not None:
            self.completed = [c.strip() for c in completed if c and c.strip()]
        return self

    def add_constraints(self, *items: str) -> "LayeredContext":
        """追加全局约束。重复项自动去重，且不会被裁剪。"""
        for it in items:
            it = (it or "").strip()
            if it and it not in self.constraints:
                self.constraints.append(it)
        return self

    def set_step(self, text: str) -> "LayeredContext":
        """设置当前阶段（阶段切换时调用，上一阶段的步骤描述被替换）。"""
        self.step = (text or "").strip()
        return self

    def add_evidence(self, hits: List[Dict[str, Any]]) -> "LayeredContext":
        """追加检索片段（按相关性降序传入）。"""
        if hits:
            self.evidence.extend(hits)
        return self

    def reset_evidence(self) -> "LayeredContext":
        """清空证据层（进入下一阶段时通常需要）。"""
        self.evidence = []
        return self

    # ------------------------------------------------------------------ #
    # 组装
    # ------------------------------------------------------------------ #
    def build(self) -> Dict[str, Any]:
        # ---- L1：任务 + 约束 + 已完成步骤 ----
        parts: List[str] = []
        if self.goal:
            parts.append(f"【任务目标】{self.goal}")
        if self.constraints:
            parts.append("【全局约束｜必须遵守】\n" + "\n".join(f"- {c}" for c in self.constraints))
        if self.completed:
            parts.append("【已完成步骤】\n" + "\n".join(f"- {c}" for c in self.completed))
        l1_text = "\n\n".join(parts)
        l1_tokens = self.count(l1_text)

        # 约束是硬要求：装不下就报错，绝不静默丢弃
        if l1_tokens > self.budget:
            raise ValueError(
                f"任务说明与全局约束本身占 {l1_tokens} tokens，已超过预算 {self.budget}。"
                f"请精简约束，或提高 token_budget。"
            )

        # ---- L2：当前步骤 ----
        l2_text = f"【当前步骤】{self.step}" if self.step else ""
        l2_tokens = self.count(l2_text)

        # L2 也必须保留（它是本轮要做的事），但会挤压证据空间
        remaining = max(0, self.budget - l1_tokens - l2_tokens)

        # ---- L3：证据（预算不足时先砍这里） ----
        l3_text = ""
        l3_tokens = 0
        kept = 0
        dropped = 0
        truncated = 0
        if remaining > 0 and self.evidence:
            packed = pack_hits(self.evidence, remaining, count_tokens=self.count)
            if packed["kept"]:
                l3_text = "【证据片段】\n" + packed["context"]
                l3_tokens = packed["used_tokens"]
                kept = packed["kept"]
                dropped = packed["dropped"]
                truncated = packed["truncated"]

        context = "\n\n".join(t for t in (l1_text, l2_text, l3_text) if t)
        used = l1_tokens + l2_tokens + l3_tokens

        return {
            "context": context,
            "layers": {"L1": l1_tokens, "L2": l2_tokens, "L3": l3_tokens},
            "used_tokens": used,
            "budget": self.budget,
            "utilization": round(used / self.budget, 4),
            "constraints": list(self.constraints),
            "evidence_kept": kept,
            "evidence_dropped": dropped,
            "evidence_truncated": truncated,
        }

    def describe(self, built: Optional[Dict[str, Any]] = None) -> str:
        """一行摘要，适合写日志或上看板。"""
        b = built or self.build()
        layers = b["layers"]
        return (
            f"分层上下文 L1 {layers['L1']} / L2 {layers['L2']} / L3 {layers['L3']} tokens"
            f"（预算 {b['budget']}，利用率 {b['utilization']:.0%}，"
            f"约束 {len(b['constraints'])} 条，证据 {b['evidence_kept']} 段"
            f"{'，丢弃 %d 段' % b['evidence_dropped'] if b['evidence_dropped'] else ''}）"
        )
