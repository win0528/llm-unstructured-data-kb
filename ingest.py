"""
可恢复的入库管线

对应策划书痛点 3.2「Demo 到生产的长程可靠性衰减」：
  - 统一的任务状态记录          -> vector_db/ingest_state.json
  - 每步失败有重试与幂等约束    -> 按文件重试，chunk id 固定，upsert 幂等
  - 失败后从中间步骤恢复        -> --resume 跳过已完成且内容未变的文件
  - 线上失败能通过 trace 定位    -> 每次运行有 run_id，逐文件记录到状态文件

与 main.py 的分工：
  main.py   一次性全量处理，简单直接
  ingest.py 面向"跑一半断了"的场景：批处理、可续跑、可重试、可审计

用法：
  python ingest.py                          # 断点续跑（默认）
  python ingest.py --force                  # 忽略已完成状态，全部重跑
  python ingest.py --retry 3                # 单文件最多重试 3 次
  python ingest.py --dry-run                # 只列出会处理哪些文件，不动库
  python ingest.py --rebuild                # 清空库与状态，全量重来
  python ingest.py --engine onnx --backend faiss
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    DATA_RAW_DIR, VECTOR_DB_DIR, VECTOR_DB_CONFIG, TEXT_CONFIG,
    MOCK_EMBEDDING_DIM, EMBEDDING_ENGINE,
)
from utils import (  # noqa: E402
    DocumentParser, TextCleaner, TextNormalizer, TextChunker,
    get_embedder, VectorStore, audit,
)
from utils.ingest_state import IngestState, file_hash  # noqa: E402

SUPPORTED_SUFFIX = {".pdf", ".docx", ".doc", ".txt", ".md", ".html", ".htm", ".csv", ".json"}
DEFAULT_STATE_FILE = VECTOR_DB_DIR / "ingest_state.json"


def process_one(file_path: Path, parser, cleaner, normalizer, chunker, embedder, store) -> dict:
    """处理单个文件：解析 -> 清洗 -> 标准化 -> 分块 -> 向量化 -> 入库。"""
    parsed = parser.parse_file(str(file_path))
    text = parsed["text"]
    if not text.strip():
        raise ValueError("文档内容为空")

    text = cleaner.clean(text)["text"]
    text = normalizer.process(text)["text"]

    chunks = chunker.chunk(text, parsed.get("metadata") or {})
    if not chunks:
        raise ValueError("分块后无有效内容")

    chunk_texts = [c["text"] for c in chunks]
    vectors = [r["embedding"] for r in embedder.embed_texts(chunk_texts)]

    metas = [{
        "source": file_path.name,
        "chunk_id": i,
        "format": parsed.get("format", file_path.suffix.lstrip(".")),
        "original_length": len(parsed["text"]),
        "cleaned_length": len(text),
    } for i in range(len(chunks))]
    ids = [f"{file_path.stem}_chunk_{i}" for i in range(len(chunks))]

    result = store.add_documents(chunk_texts, vectors, metas, ids)
    if "error" in result:
        raise RuntimeError(f"入库失败: {result['error']}")

    return {"chunks": len(chunks), "chars": len(text), "added": result.get("added", 0)}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="可恢复的入库管线（任务状态 + 断点续跑 + 失败重试）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--engine", default=EMBEDDING_ENGINE, choices=["auto", "onnx", "st", "mock"])
    ap.add_argument("--backend", default=VECTOR_DB_CONFIG["backend"],
                    choices=["auto", "faiss", "numpy", "chroma"])
    ap.add_argument("--chunk_size", type=int, default=TEXT_CONFIG["max_chunk_length"])
    ap.add_argument("--overlap", type=int, default=TEXT_CONFIG["overlap"])
    ap.add_argument("--retry", type=int, default=2, help="单文件最多尝试次数，默认 2")
    ap.add_argument("--force", action="store_true", help="忽略已完成状态，全部重新处理")
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="不用断点续跑（等价于 --force）")
    ap.add_argument("--rebuild", action="store_true", help="清空向量库与任务状态后全量重来")
    ap.add_argument("--dry-run", action="store_true", help="只列出会处理哪些文件，不动库")
    ap.add_argument("--yes", "-y", action="store_true",
                    help="跳过危险操作确认（--rebuild 会清空向量库）")
    ap.add_argument("--audit", nargs="?", const=10, type=int, metavar="N",
                    help="查看最近 N 条操作审计记录后退出（默认 10 条）")
    ap.add_argument("--state-file", default=str(DEFAULT_STATE_FILE),
                    help=f"任务状态文件，默认 {DEFAULT_STATE_FILE}")
    args = ap.parse_args()

    if args.audit:
        print(audit.render(args.audit))
        return 0

    resume = args.resume and not args.force

    # ---- 输入 ----
    if not DATA_RAW_DIR.exists():
        print(f"错误: 输入目录不存在: {DATA_RAW_DIR}")
        return 1
    files = sorted(f for f in DATA_RAW_DIR.glob("*") if f.suffix.lower() in SUPPORTED_SUFFIX)
    if not files:
        print(f"错误: 输入目录中没有支持的文件: {DATA_RAW_DIR}")
        return 1

    # ---- 向量器（先预检，避免每个文件都栽在同一个模型问题上）----
    try:
        embedder = get_embedder(model_name=None, dimension=MOCK_EMBEDDING_DIM, engine=args.engine)
        embedder.load_model()
    except Exception as e:
        print(f"错误: 向量器初始化失败: {e}")
        print("  排查: python download_model.py && python ingest.py --engine onnx")
        print("  或:   python ingest.py --engine mock")
        return 1

    # ---- 向量库 ----
    store = VectorStore(
        collection_name=VECTOR_DB_CONFIG["collection_name"],
        persist_directory=str(VECTOR_DB_DIR),
        backend=args.backend,
        embedder_signature=embedder.signature,
        normalize=VECTOR_DB_CONFIG["normalize"],
    )
    if args.rebuild and not args.dry_run:
        # 破坏性动作的人工确认（对应痛点 3.7：不可逆动作需人工确认）
        existing = store.count()
        if not args.yes and existing > 0:
            print(f"警告: --rebuild 会清空向量库（当前 {existing} 条）与任务状态，不可撤销。")
            try:
                answer = input("确认继续？输入 yes 回车：").strip().lower()
            except EOFError:
                print("非交互环境未获得确认，已取消。确需执行请显式加 --yes。")
                return 1
            if answer != "yes":
                print("已取消。")
                return 1
        store.reset()

    # ---- 任务状态 ----
    state = IngestState(
        args.state_file,
        embedder_signature=embedder.signature,
        chunk_config={"chunk_size": args.chunk_size, "overlap": args.overlap},
    ).load()
    if args.rebuild:
        state.data["files"] = {}
        if state.path.exists():
            state.path.unlink()
    run_id = state.begin_run()

    print("=" * 68)
    print("可恢复入库管线")
    print("=" * 68)
    print(f"向量器   : {embedder.describe()}")
    print(f"向量库   : [{store.backend}] {store.describe()}")
    print(f"任务状态 : {state.describe()}")
    print(f"本次运行 : {run_id}")
    print(f"模式     : {'断点续跑（跳过已完成且未变更）' if resume else '强制执行（全部重跑）'}"
          f"{'  [dry-run]' if args.dry_run else ''}")
    print()

    parser = DocumentParser()
    cleaner = TextCleaner()
    normalizer = TextNormalizer()
    chunker = TextChunker(
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
        min_chunk_length=TEXT_CONFIG["min_chunk_length"],
    )

    done = skipped = failed = 0
    failed_names = []

    for idx, f in enumerate(files, 1):
        digest = file_hash(f)
        tag = f"[{idx}/{len(files)}] {f.name}"

        if resume and state.is_done(f.name, digest):
            e = state.entry(f.name)
            print(f"{tag}  [跳过] 已完成且内容未变（{e.get('chunks', 0)} 块，hash {digest[:8]}）")
            skipped += 1
            continue

        if state.entry(f.name).get("status") == "done" and not resume:
            print(f"{tag}  [重跑] 已有完成记录，但本次强制执行")
        elif state.entry(f.name).get("status") == "failed":
            print(f"{tag}  [重试] 上次失败: {state.entry(f.name).get('error', '')[:60]}")

        if args.dry_run:
            print(f"{tag}  [would process] hash {digest[:8]}")
            continue

        state.mark_pending(f.name, digest)
        last_error = None
        for attempt in range(1, max(1, args.retry) + 1):
            state.mark_started(f.name, digest)
            try:
                info = process_one(f, parser, cleaner, normalizer, chunker, embedder, store)
                state.mark_done(f.name, info["chunks"], info["chars"])
                state.save()  # 每个文件成功就落盘，进程被杀也不会丢进度
                done += 1
                print(f"{tag}  ✓ {info['chunks']} 块 / {info['chars']} 字符"
                      f"{'（第 %d 次尝试成功）' % attempt if attempt > 1 else ''}")
                break
            except Exception as e:
                last_error = e
                if attempt < max(1, args.retry):
                    print(f"{tag}  ! 第 {attempt} 次失败，{2 * attempt}s 后重试: {e}")
                    time.sleep(2 * attempt)
                else:
                    state.mark_failed(f.name, f"{type(e).__name__}: {e}")
                    state.save()
                    failed += 1
                    failed_names.append(f.name)
                    print(f"{tag}  ✗ 失败（已尝试 {attempt} 次）: {e}")

    if not args.dry_run:
        state.save()

    total = done + skipped + failed
    print()
    print("-" * 68)
    print(f"汇总: 处理 {done} / 跳过 {skipped} / 失败 {failed}（共 {len(files)} 个文件）")
    print(f"向量库: {store.describe()}")
    print(f"任务状态: {state.path}")
    _audit = audit.summary()
    if _audit["total"]:
        print(f"审计日志: 累计 {_audit['total']} 条 -> {_audit['path']}（--audit 查看）")
    if failed_names:
        print(f"失败文件: {', '.join(failed_names)}")
        print("处理建议: 排查上面每条错误后直接重跑本命令，已成功的文件会自动跳过")
    print(f"run_id: {run_id}")
    print("-" * 68)

    if args.dry_run:
        print("\n提示: dry-run 未实际处理。去掉 --dry-run 即可执行。")
        return 0
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
