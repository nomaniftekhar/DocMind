"""Measure how well DocMind finds the right passages (hit@k and MRR).

Write a small JSON file of questions where you know the answer's source and/or a keyword
that must appear in the right passage, then compare vector, hybrid and reranked search:

    python eval_retrieval.py --workspace default --questions eval_example.json --k 5

Each case needs "question" plus "source" (file name) and/or "contains" (a phrase that
the correct passage includes).
"""
import argparse
import json
from pathlib import Path

from rag import DATA_ROOT, EMBED_PROFILES, VectorStore, read_profile, rerank

MODES = ("vector", "hybrid", "hybrid+rerank")


def run_mode(store: VectorStore, question: str, k: int, mode: str):
    if mode == "vector":
        return store.search(question, k, hybrid=False)
    if mode == "hybrid":
        return store.search(question, k, hybrid=True)
    return rerank(question, store.search(question, k * 3, hybrid=True))[:k]


def is_match(chunk, case: dict) -> bool:
    if not (case.get("source") or case.get("contains")):
        raise ValueError(f'Case needs "source" or "contains": {case.get("question")!r}')
    if case.get("source") and case["source"] != chunk.source:
        return False
    if case.get("contains") and case["contains"].lower() not in chunk.text.lower():
        return False
    return True


def evaluate(store: VectorStore, cases: list[dict], k: int = 5, modes=MODES) -> dict:
    """Return {mode: {"hit@k": float, "mrr": float}} over all cases."""
    results = {}
    for mode in modes:
        hits_found, rr_sum = 0, 0.0
        for case in cases:
            hits = run_mode(store, case["question"], k, mode)
            rank = next((i for i, (c, _) in enumerate(hits, 1) if is_match(c, case)), None)
            if rank:
                hits_found += 1
                rr_sum += 1 / rank
        results[mode] = {"hit@k": hits_found / len(cases), "mrr": rr_sum / len(cases)}
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workspace", default="default")
    ap.add_argument("--questions", required=True, help="JSON file with test questions")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--no-rerank", action="store_true", help="skip the reranking mode")
    args = ap.parse_args()

    from fastembed import TextEmbedding

    ws_dir = DATA_ROOT / args.workspace
    prof = EMBED_PROFILES[read_profile(ws_dir)]
    store = VectorStore(
        TextEmbedding(model_name=prof["model"]), str(ws_dir), prof["chunk"], prof["overlap"]
    )
    if not store.chunks:
        raise SystemExit(f"Workspace '{args.workspace}' has no indexed documents.")
    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    modes = tuple(m for m in MODES if not (args.no_rerank and m == "hybrid+rerank"))
    res = evaluate(store, cases, args.k, modes)

    print(f"\nWorkspace: {args.workspace} | {len(cases)} questions | k={args.k}\n")
    print(f"{'mode':<16}{'hit@' + str(args.k):>8}{'MRR':>8}")
    for mode, r in res.items():
        print(f"{mode:<16}{r['hit@k']:>8.2f}{r['mrr']:>8.2f}")


if __name__ == "__main__":
    main()
