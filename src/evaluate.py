"""Run retrieval and end-to-end evaluation on the benchmark."""

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from tqdm import tqdm

from src.config import BENCHMARKS_DIR
from src.generate import check_ollama_available, generate_answer
from src.retrieve import get_retriever
from src.verify import verify_answer


@dataclass
class EvalResult:
    question_id: str
    question: str
    retrieval_hit: bool
    retrieval_score: float
    answer: str
    faithfulness_score: float
    verification_passed: bool
    keyword_hit: bool
    refused: bool


def _keyword_hit(answer: str, keywords: list[str]) -> bool:
    answer_lower = answer.lower()
    return any(kw.lower() in answer_lower for kw in keywords)


def evaluate_retrieval_only() -> dict:
    benchmark = json.loads((BENCHMARKS_DIR / "qa_pairs.json").read_text(encoding="utf-8"))
    retriever = get_retriever()
    hits = 0

    for item in benchmark:
        chunks = retriever.retrieve(item["question"])
        retrieved_doc_ids = {c.doc_id for c in chunks}
        expected = set(item["expected_doc_ids"])
        if retrieved_doc_ids & expected:
            hits += 1

    recall = hits / len(benchmark) if benchmark else 0.0
    return {"retrieval_recall_at_k": round(recall, 3), "total": len(benchmark), "hits": hits}


def evaluate_full(run_llm: bool = True) -> dict:
    benchmark = json.loads((BENCHMARKS_DIR / "qa_pairs.json").read_text(encoding="utf-8"))
    retriever = get_retriever()
    results: list[EvalResult] = []

    if run_llm:
        ok, msg = check_ollama_available()
        if not ok:
            print(f"Skipping LLM eval: {msg}")
            run_llm = False

    for item in tqdm(benchmark, desc="Evaluating"):
        chunks = retriever.retrieve(item["question"])
        retrieved_doc_ids = {c.doc_id for c in chunks}
        expected = set(item["expected_doc_ids"])
        retrieval_hit = bool(retrieved_doc_ids & expected)
        top_score = chunks[0].score if chunks else 0.0

        if run_llm:
            generated = generate_answer(item["question"], chunks)
            verification = verify_answer(generated.answer, generated.citations, chunks)
            results.append(
                EvalResult(
                    question_id=item["id"],
                    question=item["question"],
                    retrieval_hit=retrieval_hit,
                    retrieval_score=round(top_score, 3),
                    answer=generated.answer,
                    faithfulness_score=verification.faithfulness_score,
                    verification_passed=verification.passed,
                    keyword_hit=_keyword_hit(generated.answer, item["keywords"]),
                    refused=generated.refused,
                )
            )
        else:
            results.append(
                EvalResult(
                    question_id=item["id"],
                    question=item["question"],
                    retrieval_hit=retrieval_hit,
                    retrieval_score=round(top_score, 3),
                    answer="(LLM skipped)",
                    faithfulness_score=0.0,
                    verification_passed=False,
                    keyword_hit=False,
                    refused=False,
                )
            )

    retrieval_recall = sum(1 for r in results if r.retrieval_hit) / len(results)
    summary = {
        "retrieval_recall_at_k": round(retrieval_recall, 3),
        "total_questions": len(results),
        "llm_enabled": run_llm,
    }

    if run_llm:
        non_refused = [r for r in results if not r.refused]
        summary.update(
            {
                "avg_faithfulness": round(
                    sum(r.faithfulness_score for r in non_refused) / max(len(non_refused), 1), 3
                ),
                "verification_pass_rate": round(
                    sum(1 for r in non_refused if r.verification_passed) / max(len(non_refused), 1),
                    3,
                ),
                "keyword_accuracy": round(
                    sum(1 for r in non_refused if r.keyword_hit) / max(len(non_refused), 1), 3
                ),
            }
        )

    output = {
        "summary": summary,
        "results": [asdict(r) for r in results],
    }

    out_path = BENCHMARKS_DIR / "eval_results.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Full results saved to {out_path}")
    return output


if __name__ == "__main__":
    retrieval_only = "--retrieval-only" in sys.argv
    if retrieval_only:
        print(json.dumps(evaluate_retrieval_only(), indent=2))
    else:
        evaluate_full(run_llm="--no-llm" not in sys.argv)
