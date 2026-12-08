"""
能力注册表（Skill Registry 的缩小版）

对应策划书痛点 3.1「项目制交付的能力复用困境」的可验证信号：
  - 能力的注册、版本、依赖是否有统一入口
  - 同一类能力是否被重复实现

原来的问题：`get_embedder` 里用 if/elif 硬编码三种向量器，加一个实现要改门面、
依赖检查散落各处、也没办法回答"现在有哪些能力可用"。

做法：每个能力自带元数据（名称 / 版本 / 依赖 / 描述），注册一次、全局可查；
门面只负责"选哪个"，不再负责"怎么造"。

新增一个能力只需要：

    @EMBEDDER_REGISTRY.register("my_embedder", version="1.0",
                                requires=("some_lib",), description="...")
    def _create_my_embedder(**kwargs):
        return MyEmbedder(**kwargs)

用法：
    from utils.registry import EMBEDDER_REGISTRY

    EMBEDDER_REGISTRY.names()          # ['mock', 'onnx', 'st']
    EMBEDDER_REGISTRY.get("onnx")      # Capability(...)
    EMBEDDER_REGISTRY.describe()       # 供 CLI / 界面展示
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Capability:
    """一个可注册的能力。"""

    name: str
    factory: Callable[..., Any]
    description: str = ""
    version: str = "1.0"
    requires: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()
    probe: Optional[Callable[..., bool]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def missing_deps(self) -> List[str]:
        """返回缺失的第三方依赖（导入名）。"""
        missing = []
        for mod in self.requires:
            try:
                if importlib.util.find_spec(mod) is None:
                    missing.append(mod)
            except (ImportError, ValueError):
                missing.append(mod)
        return missing

    def available(self) -> bool:
        """依赖是否齐全。注意：依赖齐全不等于能直接用（比如模型还没下载）。"""
        return not self.missing_deps()

    def ready(self, **kwargs: Any) -> bool:
        """依赖齐全 **且** 通过 probe（若有）。probe 用于判断模型/配置等运行时条件。"""
        if not self.available():
            return False
        if self.probe is None:
            return True
        try:
            return bool(self.probe(**kwargs))
        except Exception:
            return False

    def to_dict(self) -> Dict[str, Any]:
        missing = self.missing_deps()
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "requires": list(self.requires),
            "missing": missing,
            "available": not missing,
            "has_probe": self.probe is not None,
            "tags": list(self.tags),
            "meta": dict(self.meta),
        }


class Registry:
    """按名字管理一组能力。"""

    def __init__(self, kind: str):
        self.kind = kind
        self._items: Dict[str, Capability] = {}

    # ------------------------------------------------------------------ #
    # 注册
    # ------------------------------------------------------------------ #
    def register(
        self,
        name: str,
        *,
        version: str = "1.0",
        requires: Tuple[str, ...] = (),
        description: str = "",
        tags: Tuple[str, ...] = (),
        probe: Optional[Callable[..., bool]] = None,
        **meta: Any,
    ):
        """装饰器：把一个工厂函数注册为能力。"""
        key = name.lower().strip()
        if not key:
            raise ValueError("能力名称不能为空")

        def decorator(factory: Callable[..., Any]):
            if key in self._items:
                raise ValueError(f"{self.kind} 能力 '{key}' 已注册，不允许重复")
            self._items[key] = Capability(
                name=key,
                factory=factory,
                description=description,
                version=version,
                requires=tuple(requires),
                tags=tuple(tags),
                probe=probe,
                meta=dict(meta),
            )
            return factory

        return decorator

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def get(self, name: str) -> Optional[Capability]:
        return self._items.get((name or "").lower().strip())

    def names(self) -> List[str]:
        return sorted(self._items)

    def all(self) -> List[Capability]:
        return [self._items[n] for n in self.names()]

    def available_names(self) -> List[str]:
        return [c.name for c in self.all() if c.available()]

    def ready_names(self, **kwargs: Any) -> List[str]:
        """依赖齐全且 probe 通过的（真正可以拿来用的）。"""
        return [c.name for c in self.all() if c.ready(**kwargs)]

    def is_ready(self, name: str, **kwargs: Any) -> bool:
        cap = self.get(name)
        return bool(cap and cap.ready(**kwargs))

    def describe(self) -> List[Dict[str, Any]]:
        return [c.to_dict() for c in self.all()]

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None

    def __len__(self) -> int:
        return len(self._items)

    # ------------------------------------------------------------------ #
    # 创建
    # ------------------------------------------------------------------ #
    def create(self, name: str, **kwargs: Any) -> Any:
        """按名字创建实例；缺依赖时抛出带安装提示的异常。"""
        cap = self.get(name)
        if cap is None:
            raise ValueError(
                f"未知的 {self.kind}: {name!r}，可选: {', '.join(self.names()) or '（无）'}"
            )
        missing = cap.missing_deps()
        if missing:
            raise RuntimeError(
                f"{self.kind} '{cap.name}' 缺少依赖: {', '.join(missing)}\n"
                f"        安装: pip install {' '.join(missing)}"
            )
        return cap.factory(**kwargs)

    def render_table(self) -> str:
        """生成供终端展示的表格文本。"""
        rows = self.describe()
        if not rows:
            return f"（{self.kind} 注册表为空）"
        width = max(len(r["name"]) for r in rows) + 2
        lines = [f"{'名称':<{width}}{'版本':<8}{'依赖':<24}{'状态':<6}说明"]
        lines.append("-" * (width + 8 + 24 + 6 + 30))
        for r in rows:
            deps = ", ".join(r["requires"]) or "-"
            status = "可用" if r["available"] else "缺依赖"
            lines.append(f"{r['name']:<{width}}{r['version']:<8}{deps:<24}{status:<6}{r['description']}")
        return "\n".join(lines)


# 全局注册表：文本向量器
EMBEDDER_REGISTRY = Registry("embedder")
