from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable
import json
import random


@dataclass
class Problem:
    problem_id: str
    dataset: str
    prompt: str
    gold: str
    answer_type: str = "math"
    metadata: dict | None = None

    def to_dict(self):
        return asdict(self)


def load_math500(limit: int | None = None, seed: int = 17) -> list[Problem]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = []
    for i, x in enumerate(ds):
        problem = x.get("problem") or x.get("question")
        answer = x.get("answer") or x.get("solution")

        if answer is None and x.get("solution") is not None:
            from .verifier import extract_boxed
            answer = extract_boxed(x["solution"]) or x["solution"]
        rows.append(Problem(
            problem_id=f"math500-{i:04d}", dataset="MATH500",
            prompt=str(problem), gold=str(answer), answer_type="math",
            metadata={k: v for k, v in x.items() if k not in {"problem", "question", "answer", "solution"}},
        ))
    if limit is not None and limit < len(rows):
        rng = random.Random(seed)
        rows = rng.sample(rows, limit)
        rows.sort(key=lambda p: p.problem_id)
    return rows


def load_gsm8k(limit: int | None = None, seed: int = 17) -> list[Problem]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for i, x in enumerate(ds):
        answer = str(x["answer"]).split("####")[-1].strip()
        rows.append(Problem(
            problem_id=f"gsm8k-{i:04d}", dataset="GSM8K",
            prompt=str(x["question"]), gold=answer, answer_type="number", metadata={}
        ))
    if limit is not None and limit < len(rows):
        rng = random.Random(seed)
        rows = rng.sample(rows, limit)
        rows.sort(key=lambda p: p.problem_id)
    return rows


def save_problems(problems: Iterable[Problem], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")


def load_problems(path: str | Path) -> list[Problem]:
    out = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(Problem(**json.loads(line)))
    return out


def build_standard_prompt(problem: Problem) -> str:
    if problem.answer_type in {"math", "number"}:
        return (
            f"Solve the following problem carefully. Reason step by step, and when you are done, "
            f"give the final answer in \\boxed{{...}}.\n\nProblem:\n{problem.prompt}"
        )
    return problem.prompt
