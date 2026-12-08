"""
能力注册表自测

验证 Registry 的核心契约：
  - 注册、查询、重复注册保护
  - 依赖检查（缺依赖的能力可用但不可就绪）
  - probe 钩子（依赖齐但模型没下载的半就绪状态）
  - auto 场景下 ready_names 的筛选
  - 全局 EMBEDDER_REGISTRY 三个引擎都在

用法:
  python tests/test_registry.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.registry import Registry, EMBEDDER_REGISTRY  # noqa: E402


def main() -> int:
    print("Registry 自测")

    r = Registry("demo")

    # 1) 注册与查询
    @r.register("alpha", version="1.2", description="第一个能力")
    def _alpha(**kw):
        return "alpha-instance"

    @r.register("beta", requires=("definitely_not_a_real_module_xyz",), description="缺依赖")
    def _beta(**kw):
        return "beta-instance"

    assert r.names() == ["alpha", "beta"], r.names()
    assert r.get("ALPHA").version == "1.2", "查询应大小写不敏感"
    assert "alpha" in r and "gamma" not in r
    print(f"  [OK] 注册与查询（{', '.join(r.names())}）")

    # 2) 重复注册要报错，避免同名覆盖导致行为漂移
    try:
        @r.register("alpha")
        def _dup(**kw):
            return None
    except ValueError as e:
        assert "已注册" in str(e)
    else:
        raise AssertionError("重复注册未报错")
    print("  [OK] 重复注册被拒绝")

    # 3) 依赖检查
    assert r.get("alpha").available() is True
    assert r.get("beta").available() is False
    assert r.get("beta").missing_deps() == ["definitely_not_a_real_module_xyz"]
    assert r.available_names() == ["alpha"]
    print("  [OK] 依赖检查：缺依赖的能力标记为不可用")

    # 4) probe：依赖齐全但运行时条件不满足 -> ready=False
    @r.register("gamma", probe=lambda flag=False: flag, description="需要 flag")
    def _gamma(**kw):
        return "gamma-instance"

    assert r.get("gamma").available() is True
    assert r.get("gamma").ready() is False, "probe 返回 False 时不该 ready"
    assert r.get("gamma").ready(flag=True) is True, "probe 参数未透传"
    assert r.ready_names() == ["alpha"]
    assert r.ready_names(flag=True) == ["alpha", "gamma"]
    print("  [OK] probe 钩子：区分「依赖齐全」与「真正可用」")

    # 5) 创建：缺依赖时给出安装提示，而不是单抛 ImportError
    assert r.create("alpha") == "alpha-instance"
    try:
        r.create("beta")
    except RuntimeError as e:
        assert "缺少依赖" in str(e) and "pip install" in str(e)
    else:
        raise AssertionError("缺依赖的能力竟创建成功")

    try:
        r.create("not_exist")
    except ValueError as e:
        assert "未知的 demo" in str(e)
    print("  [OK] create：缺依赖/未知名称都有明确报错")

    # 6) 表格渲染不炸，且包含全部能力
    table = r.render_table()
    for name in r.names():
        assert name in table
    print(f"  [OK] render_table 渲染 {len(r.names())} 行")

    # 7) 全局向量器注册表：三个引擎都在
    assert EMBEDDER_REGISTRY.names() == ["mock", "onnx", "st"], EMBEDDER_REGISTRY.names()
    for name in ("mock", "onnx", "st"):
        cap = EMBEDDER_REGISTRY.get(name)
        assert cap.description and cap.version
    assert "mock" in EMBEDDER_REGISTRY.ready_names(), "零依赖的 mock 必须永远可用"
    print(f"  [OK] 全局 EMBEDDER_REGISTRY: {', '.join(EMBEDDER_REGISTRY.names())}")

    print("\n全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
