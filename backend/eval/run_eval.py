"""
Phase 3: RAG evaluation script.
Runs a golden Q&A dataset through the pipeline and measures:
  - Faithfulness: are claims supported by retrieved chunks?
  - Answer relevance: does the answer address the question?

Usage:
    python eval/run_eval.py --threshold 0.75

Exits with code 1 if any metric drops below threshold (used by CI).
"""
import argparse
import json
import sys
import os
from datetime import datetime
from pathlib import Path

# Add parent to path so we can import app modules
sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Golden dataset (expand this to 50-200 pairs for production) ──────────────
GOLDEN_QA = [
    {
        "question": "What is the filing fee for Form N-400?",
        "expected_keywords": ["fee", "N-400", "naturalization"],
    },
    {
        "question": "How long must a permanent resident wait before applying for naturalization?",
        "expected_keywords": ["5 years", "3 years", "permanent resident"],
    },
    {
        "question": "What documents are required when filing Form I-485?",
        "expected_keywords": ["passport", "photo", "medical", "birth certificate"],
    },
]


def evaluate(threshold: float):
    from app.core.retrieval import RetrievalEngine
    from app.core.rag_chain import generate_answer

    engine = RetrievalEngine()
    results = []
    passed = 0

    print(f"\nRunning eval on {len(GOLDEN_QA)} golden Q&A pairs...\n")

    for i, item in enumerate(GOLDEN_QA):
        question = item["question"]
        expected_keywords = item["expected_keywords"]

        chunks = engine.retrieve(question)
        if not chunks:
            results.append({"question": question, "passed": False, "reason": "No chunks retrieved"})
            continue

        result = generate_answer(question, chunks)
        answer = result["answer"].lower()

        # Simple keyword coverage as faithfulness proxy
        # (Replace with RAGAS in Phase 3 for production)
        hits = sum(1 for kw in expected_keywords if kw.lower() in answer)
        coverage = hits / len(expected_keywords)

        passed_this = coverage >= threshold
        if passed_this:
            passed += 1

        results.append({
            "question": question,
            "answer_preview": answer[:200],
            "keyword_coverage": coverage,
            "passed": passed_this,
            "chunks_used": result["chunks_used"],
        })

        status = "✓" if passed_this else "✗"
        print(f"  [{status}] Q{i+1}: coverage={coverage:.2f} | {question[:60]}...")

    overall_score = passed / len(GOLDEN_QA)
    print(f"\nResult: {passed}/{len(GOLDEN_QA)} passed | Score: {overall_score:.2f} | Threshold: {threshold}")

    # Save report
    report_dir = Path(__file__).parent / "reports"
    report_dir.mkdir(exist_ok=True)
    report_path = report_dir / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(report_path, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "overall_score": overall_score,
            "threshold": threshold,
            "passed": passed,
            "total": len(GOLDEN_QA),
            "results": results,
        }, f, indent=2)
    print(f"Report saved: {report_path}")

    if overall_score < threshold:
        print(f"\n❌ EVAL FAILED: {overall_score:.2f} < threshold {threshold}")
        sys.exit(1)
    else:
        print(f"\n✅ EVAL PASSED: {overall_score:.2f} >= threshold {threshold}")
        sys.exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.75)
    args = parser.parse_args()
    evaluate(args.threshold)
