"""
检索质量评测与自动化回归

对应策划书痛点 3.4「评测与验收基准缺位」的可验证信号：
  - 是否存在固定评测集与自动化回归
  - 每次模型 / 分块 / 后端变更后是否有前后对比数据
  - 成功率、延迟是否有统一口径

用法：
  python eval/run_eval.py                          # 用现有 vector_db 评测
  python eval/run_eval.py --rebuild                # 从 data_raw 重建临时库后评测（推荐，可复现）
  python eval/run_eval.py --engine mock            # 指定向量器
  python eval/run_eval.py --compare mock onnx      # 多引擎横向对比
  python eval/run_eval.py --k 3 --json-only        # 只输出 JSON，便于 CI

指标口径：
  hit@1 / hit@k   期望来源是否出现在第 1 位 / 前 k 位
  MRR             第一个命中期望来源的排名倒数均值（未命中记 0）
  拒答率          负样本 top1 分数低于阈值的比例
  延迟            p50 / p95（毫秒）

退出码：0 达标，1 未达标（可用于 CI 门禁）
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    DATA_RAW_DIR, TEXT_CONFIG, VECTOR_DB_DIR, VECTOR_DB_CONFIG, MOCK_EMBEDDING_DIM,
)
from utils import (  # noqa: E402
    DocumentParser, TextCleaner, TextNormalizer, TextChunker,
    get_embedder, VectorStore,
)

QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.json"
OUTPUT_DIR = PROJECT_ROOT / "eval" / "reports"
SUPPORTED_SUFFIX = {".pdf", ".docx", ".doc", ".txt", ".md", ".html", ".htm", ".csv", ".json"}


# ---------------------------------------------------------------------- #
# 语料准备
# ---------------------------------------------------------------------- #
def build_eval_store(
    engine: str,
    backend: str,
    persist_dir: str | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
):
    """
    从 data_raw 重新解析、清洗、分块并建库。

    每次评测都走同一套处理流程，保证不同时间跑的分数可比 —— 否则库里数据一变，
    「这次提升」到底是代码改的还是语料变的就说不清了。
    """
    parser = DocumentParser()
    cleaner = TextCleaner()
    normalizer = TextNormalizer()
    cs = chunk_size or TEXT_CONFIG["max_chunk_length"]
    ov = overlap if overlap is not None else TEXT_CONFIG["overlap"]
    chunker = TextChunker(
        chunk_size=cs,
        chunk_overlap=ov,
        min_chunk_length=TEXT_CONFIG["min_chunk_length"],
    )

    files = sorted(f for f in DATA_RAW_DIR.glob("*") if f.suffix.lower() in SUPPORTED_SUFFIX)
    texts, metas, ids = [], [], []
    for f in files:
        parsed = parser.parse_file(str(f))
        text = cleaner.clean(parsed["text"])["text"]
        text = normalizer.process(text)["text"]
        chunks = chunker.chunk(text, parsed.get("metadata") or {})
        for i, c in enumerate(chunks):
            texts.append(c["text"])
            metas.append({"source": f.name, "chunk_id": i})
            ids.append(f"{f.stem}_chunk_{i}")

    embedder = get_embedder(
        model_name=None, dimension=MOCK_EMBEDDING_DIM, engine=engine,
    )
    embedder.load_model()

    tmp = persist_dir or tempfile.mkdtemp(prefix="eval_kb_")
    store = VectorStore(
        collection_name="eval_kb",
        persist_directory=tmp,
        backend=backend,
        embedder_signature=embedder.signature,
        normalize=VECTOR_DB_CONFIG["normalize"],
    )
    vectors = [r["embedding"] for r in embedder.embed_texts(texts)]
    result = store.add_documents(texts, vectors, metas, ids)
    if "error" in result:
        raise RuntimeError(f"建库失败: {result['error']}")

    return store, embedder, len(files), len(texts), cs, ov


def open_existing_store(engine: str, backend: str):
    embedder = get_embedder(
        model_name=None, dimension=MOCK_EMBEDDING_DIM, engine=engine,
    )
    embedder.load_model()
    store = VectorStore(
        collection_name=VECTOR_DB_CONFIG["collection_name"],
        persist_directory=str(VECTOR_DB_DIR),
        backend=backend,
        embedder_signature=embedder.signature,
        normalize=VECTOR_DB_CONFIG["normalize"],
    )
    return store, embedder, None, store.count()


# ---------------------------------------------------------------------- #
# 评测
# ---------------------------------------------------------------------- #
def evaluate(store, embedder, spec: dict, k: int, repeat: int) -> dict:
    cases = spec["cases"]
    threshold = float(spec.get("negative_threshold", 0.35))
    rows = []

    for case in cases:
        query = case["question"]
        latencies, hits = [], []
        for _ in range(repeat):
            t0 = time.perf_counter()
            emb = embedder.embed_single(query, is_query=True)["embedding"]
            hits = store.search(emb, n_results=k)
            latencies.append((time.perf_counter() - t0) * 1000)

        sources = [h["metadata"].get("source", "") for h in hits]
        expected = case.get("expected_sources") or []
        rank = None
        if expected:
            rank = next((i + 1 for i, s in enumerate(sources) if s in expected), None)

        rows.append({
            "id": case["id"],
            "group": case.get("group", "unknown"),
            "question": query,
            "expected": expected,
            "top_sources": sources,
            "top1_score": round(hits[0]["score"], 4) if hits else None,
            "rank": rank,
            "latency_ms": round(statistics.median(latencies), 2),
            "note": case.get("note", ""),
        })

    positives = [r for r in rows if r["expected"]]
    negatives = [r for r in rows if not r["expected"]]

    def agg(subset):
        if not subset:
            return {"n": 0, "hit@1": None, "hit@k": None, "mrr": None}
        ranks = [r["rank"] for r in subset]
        return {
            "n": len(subset),
            "hit@1": round(sum(1 for x in ranks if x == 1) / len(ranks), 4),
            "hit@k": round(sum(1 for x in ranks if x and x <= k) / len(ranks), 4),
            "mrr": round(sum((1.0 / x) if x else 0.0 for x in ranks) / len(ranks), 4),
        }

    groups = {}
    for g in sorted({r["group"] for r in positives}):
        groups[g] = agg([r for r in positives if r["group"] == g])
    overall = agg(positives)

    lat = sorted(r["latency_ms"] for r in rows)

    def pct(p):
        if not lat:
            return 0.0
        idx = min(int(len(lat) * p), len(lat) - 1)
        return round(lat[idx], 2)

    rejected = sum(
        1 for r in negatives
        if r["top1_score"] is not None and r["top1_score"] < threshold
    )

    return {
        "k": k,
        "groups": groups,
        "overall": overall,
        "negative": {
            "n": len(negatives),
            "rejected": rejected,
            "rate": round(rejected / len(negatives), 4) if negatives else None,
            "threshold": threshold,
        },
        "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "max": lat[-1] if lat else 0},
        "rows": rows,
    }


def render(result: dict, engine: str, backend: str, corpus_info: str, gate: float) -> None:
    g = result["overall"]
    print("=" * 74)
    print("检索质量评测")
    print("=" * 74)
    print(f"向量器: {engine}    向量库后端: {backend}    k={result['k']}")
    print(f"语料: {corpus_info}")
    print()
    print(f"{'分组':<12}{'条数':>5}{'hit@1':>9}{'hit@k':>9}{'MRR':>9}")
    print("-" * 74)
    for name, m in result["groups"].items():
        print(f"{name:<12}{m['n']:>5}{m['hit@1']:>9.3f}{m['hit@k']:>9.3f}{m['mrr']:>9.3f}")
    print("-" * 74)
    print(f"{'合计':<12}{g['n']:>5}{g['hit@1']:>9.3f}{g['hit@k']:>9.3f}{g['mrr']:>9.3f}")

    neg = result["negative"]
    print()
    if neg["n"]:
        print(f"负样本拒答: {neg['rejected']}/{neg['n']} = {neg['rate']:.1%}（阈值 top1 < {neg['threshold']}）")
    lat = result["latency_ms"]
    print(f"延迟: p50 {lat['p50']}ms / p95 {lat['p95']}ms / max {lat['max']}ms")

    print()
    misses = [r for r in result["rows"] if r["expected"] and r["rank"] != 1]
    if misses:
        print("未命中或未排第一的用例:")
        for r in misses:
            top = r["top_sources"][0] if r["top_sources"] else "-"
            print(f"  [{r['id']}] {r['question'][:28]:<30} 期望 {r['expected']} 实际 {top} (rank={r['rank']})")
        print()

    passed = g["hit@k"] is not None and g["hit@k"] >= gate
    mark = "PASS" if passed else "FAIL"
    print(f"回归门禁: hit@{result['k']} {g['hit@k']:.3f} {'≥' if passed else '<'} {gate}  ->  {mark}")
    print("=" * 74)
    result["gate"] = {"threshold": gate, "passed": passed}


# ---------------------------------------------------------------------- #
# 入口
# ---------------------------------------------------------------------- #
def run_one(
    engine: str,
    backend: str,
    spec: dict,
    k: int,
    repeat: int,
    rebuild: bool,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> dict:
    if rebuild:
        store, embedder, n_files, n_chunks, cs, ov = build_eval_store(
            engine, backend, chunk_size=chunk_size, overlap=overlap
        )
        corpus_info = f"data_raw 重建（{n_files} 文件 / {n_chunks} 块 / chunk={cs} overlap={ov}）"
    else:
        store, embedder, _, n_chunks = open_existing_store(engine, backend)
        corpus_info = f"现有 vector_db（{n_chunks} 块）"
        cs, ov = None, None

    result = evaluate(store, embedder, spec, k, repeat)
    result.update({
        "engine": engine,
        "backend": backend,
        "chunk_size": cs,
        "overlap": ov,
        "chunks": n_chunks,
        "embedder_signature": embedder.signature,
        "corpus": corpus_info,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    })
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="检索质量评测与自动化回归")
    ap.add_argument("--engine", default="auto", choices=["auto", "onnx", "st", "mock"])
    ap.add_argument("--backend", default="auto", choices=["auto", "faiss", "numpy", "chroma"])
    ap.add_argument("--k", type=int, default=None, help="截断位次，默认取评测集里的 default_k")
    ap.add_argument("--repeat", type=int, default=3, help="每条查询重复次数（取延迟中位数）")
    ap.add_argument("--rebuild", action="store_true", help="从 data_raw 重建临时库后评测（推荐）")
    ap.add_argument("--compare", nargs="+", metavar="ENGINE", help="多引擎横向对比，如 --compare mock onnx")
    ap.add_argument("--gate", type=float, default=0.80, help="hit@k 回归门禁阈值，默认 0.80")
    ap.add_argument("--json-only", action="store_true", help="只输出 JSON 摘要，不打印表格")
    ap.add_argument("--save", action="store_true", help="保存报告到 eval/reports/")
    ap.add_argument("--chunk-size", type=int, default=None, help="分块大小（仅重建时生效）")
    ap.add_argument("--overlap", type=int, default=None, help="分块重叠（仅重建时生效）")
    ap.add_argument("--sweep", nargs="+", type=int, metavar="CHUNK",
                    help="扫描多个分块大小并对比，如 --sweep 256 384 512 768 1024")
    args = ap.parse_args()

    if not QUESTIONS_PATH.exists():
        print(f"评测集不存在: {QUESTIONS_PATH}")
        return 1
    spec = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    k = args.k or int(spec.get("default_k", 5))

    # ---- 分块参数扫描（benchmark 的标准用法：用数据挑参数，而不是拍脑袋） ----
    if args.sweep:
        if not args.rebuild:
            print("提示: --sweep 会自动从 data_raw 重建库（等同于 --rebuild）\n")
        print("=" * 78)
        print(f"分块参数扫描    engine={args.engine}  backend={args.backend}  k={k}")
        print("=" * 78)
        print(f"{'chunk':>6}{'overlap':>9}{'块数':>6}{'hit@1':>9}{'hit@k':>9}{'MRR':>9}{'p95(ms)':>10}")
        print("-" * 78)
        best = None
        sweep_rows = []
        for cs in args.sweep:
            ov = args.overlap if args.overlap is not None else max(10, cs // 8)
            try:
                r = run_one(args.engine, args.backend, spec, k, args.repeat, True, cs, ov)
            except Exception as e:
                print(f"{cs:>6}{ov:>9}  评测失败: {e}")
                continue
            o = r["overall"]
            print(f"{cs:>6}{ov:>9}{r['chunks']:>6}{o['hit@1']:>9.3f}{o['hit@k']:>9.3f}"
                  f"{o['mrr']:>9.3f}{r['latency_ms']['p95']:>10.1f}")
            sweep_rows.append({
                "chunk_size": cs, "overlap": ov, "chunks": r["chunks"],
                "hit@1": o["hit@1"], "hit@k": o["hit@k"], "mrr": o["mrr"],
                "p95_ms": r["latency_ms"]["p95"],
            })
            key = (o["hit@1"], o["mrr"])
            if best is None or key > best[0]:
                best = (key, cs, ov, r)
        print("-" * 78)
        if best:
            print(f"推荐: chunk={best[1]}  overlap={best[2]}   "
                  f"(hit@1={best[0][0]:.3f}, MRR={best[0][1]:.3f}, 块数={best[3]['chunks']})")
            if args.save:
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                out = OUTPUT_DIR / f"sweep_{datetime.now():%Y%m%d_%H%M%S}.json"
                out.write_text(json.dumps({
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "engine": args.engine, "backend": args.backend, "k": k,
                    "rows": sweep_rows,
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"报告已保存: {out}")
        return 0

    engines = args.compare or [args.engine]
    reports = []

    for engine in engines:
        try:
            r = run_one(engine, args.backend, spec, k, args.repeat, args.rebuild,
                        args.chunk_size, args.overlap)
        except Exception as e:
            print(f"[{engine}] 评测失败: {e}")
            continue
        reports.append(r)
        if not args.json_only:
            render(r, engine, r["backend"], r["corpus"], args.gate)
            print()

    if not reports:
        return 1

    # 多引擎对比表
    if len(reports) > 1 and not args.json_only:
        print("\n" + "=" * 74)
        print("横向对比")
        print("=" * 74)
        print(f"{'引擎':<10}{'hit@1':>9}{'hit@k':>9}{'MRR':>9}{'拒答率':>9}{'p95(ms)':>10}")
        print("-" * 74)
        for r in reports:
            neg = r["negative"]["rate"]
            print(f"{r['engine']:<10}{r['overall']['hit@1']:>9.3f}{r['overall']['hit@k']:>9.3f}"
                  f"{r['overall']['mrr']:>9.3f}{(neg if neg is not None else 0):>9.1%}"
                  f"{r['latency_ms']['p95']:>10.1f}")

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "k": k,
        "reports": [{kk: vv for kk, vv in r.items() if kk != "rows"} for r in reports],
    }

    if args.json_only:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUTPUT_DIR / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告已保存: {out}")

    return 0 if all(r.get("gate", {}).get("passed") for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
