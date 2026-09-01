"""
Evaluation harness for the LangChain-based RAG pipeline.

Reports:
  1. Retrieval quality  -- hit rate@k and precision@k against a labeled
     eval set (did we retrieve a chunk from the expected source/page?)
  2. Answer faithfulness -- an LLM-as-judge score (1-5), via the same
     ChatOllama model used elsewhere, for whether the generated answer is
     supported by the retrieved context.
  3. Latency            -- retrieval vs generation time.

Usage:
    python -m src.evaluate --eval-file eval/eval_questions.json data/report.pdf data/notes.txt
"""
from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from typing import List

from .chain import format_docs
from .config import settings
from .llm import get_llm
from .pipeline import RAGPipeline, RAGResult

JUDGE_PROMPT = """You are grading whether an AI-generated answer is faithful \
to (i.e. fully supported by, with no fabricated claims) the given context.

Context:
{context}

Question: {question}

Answer to grade: {answer}

Rate faithfulness on a 1-5 scale:
5 = fully supported by context, no fabrication
3 = partially supported, some unsupported claims
1 = mostly or entirely unsupported / hallucinated

Respond with ONLY a single digit (1-5)."""


@dataclass
class EvalCase:
    question: str
    expected_sources: List[dict]  # [{"source": "file.pdf", "page": 3}, ...]


@dataclass
class EvalOutcome:
    question: str
    hit: bool
    precision_at_k: float
    faithfulness: int
    retrieval_latency_s: float
    generation_latency_s: float


def load_eval_set(path: str) -> List[EvalCase]:
    with open(path) as f:
        raw = json.load(f)
    return [EvalCase(question=r["question"], expected_sources=r["expected_sources"]) for r in raw]


def _is_expected_hit(result: RAGResult, expected: List[dict]) -> tuple[bool, float]:
    expected_keys = {(e["source"], e.get("page")) for e in expected}
    matched = 0
    for s in result.sources:
        source = s.metadata.get("source")
        page = s.metadata.get("page")
        if (source, page) in expected_keys or any(source == e["source"] for e in expected):
            matched += 1
    hit = matched > 0
    precision = matched / len(result.sources) if result.sources else 0.0
    return hit, precision


def judge_faithfulness(result: RAGResult, judge_model: str | None = None) -> int:
    judge = get_llm(judge_model or settings.ollama_llm_model, temperature=0.0)
    context = format_docs(result.sources)
    prompt = JUDGE_PROMPT.format(context=context, question=result.query, answer=result.answer)
    response = judge.invoke(prompt)
    text = response.content.strip()
    for ch in text:
        if ch.isdigit() and 1 <= int(ch) <= 5:
            return int(ch)
    return 3  # fallback if the judge didn't return a clean digit


def run_evaluation(pipeline: RAGPipeline, eval_cases: List[EvalCase]) -> List[EvalOutcome]:
    outcomes = []
    for case in eval_cases:
        result = pipeline.ask(case.question)
        hit, precision = _is_expected_hit(result, case.expected_sources)
        faithfulness = judge_faithfulness(result) if result.sources else 1
        outcomes.append(
            EvalOutcome(
                question=case.question,
                hit=hit,
                precision_at_k=precision,
                faithfulness=faithfulness,
                retrieval_latency_s=result.retrieval_latency_s,
                generation_latency_s=result.generation_latency_s,
            )
        )
    return outcomes


def summarize(outcomes: List[EvalOutcome]) -> dict:
    if not outcomes:
        return {}
    return {
        "n_questions": len(outcomes),
        "hit_rate": sum(o.hit for o in outcomes) / len(outcomes),
        "mean_precision_at_k": statistics.mean(o.precision_at_k for o in outcomes),
        "mean_faithfulness": statistics.mean(o.faithfulness for o in outcomes),
        "mean_retrieval_latency_s": statistics.mean(o.retrieval_latency_s for o in outcomes),
        "mean_generation_latency_s": statistics.mean(o.generation_latency_s for o in outcomes),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", default="eval/eval_questions.json")
    parser.add_argument("--output", default="eval/results.json")
    parser.add_argument(
        "files", nargs="+", help="Document files to index before evaluating (.pdf/.txt/.md)"
    )
    args = parser.parse_args()

    pipeline = RAGPipeline()
    pipeline.build_index_from_files(args.files)

    eval_cases = load_eval_set(args.eval_file)
    outcomes = run_evaluation(pipeline, eval_cases)
    summary = summarize(outcomes)

    print("\n=== Evaluation Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")

    with open(args.output, "w") as f:
        json.dump({"summary": summary, "cases": [asdict(o) for o in outcomes]}, f, indent=2)
    print(f"\nFull results written to {args.output}")


if __name__ == "__main__":
    main()
