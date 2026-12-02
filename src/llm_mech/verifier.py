from __future__ import annotations

import math
import re
from typing import Any


BOX_RE = re.compile(r"\\boxed\s*\{")
SPECIAL_TOKEN_RE = re.compile(r"<[｜|][^>]*[｜|]>")


def _strip_special_tokens(text: str) -> str:
    return SPECIAL_TOKEN_RE.sub(" ", text)


def extract_boxed(text: str) -> str | None:
    if not text:
        return None
    text = _strip_special_tokens(text)
    starts = [m.start() for m in BOX_RE.finditer(text)]
    if not starts:
        return None
    start = starts[-1]
    brace = text.find("{", start)
    if brace < 0:
        return None
    depth = 0
    for i in range(brace, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1:i].strip()
    return None


def extract_final_answer(text: str) -> str:
    text = _strip_special_tokens(text)
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    patterns = [
        r"(?i)final answer\s*(?:is|:)?\s*([^\n]+)",
        r"(?i)answer\s*(?:is|:)?\s*([^\n]+)",
    ]
    for p in patterns:
        ms = list(re.finditer(p, text))
        if ms:
            return ms[-1].group(1).strip()
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return lines[-1] if lines else ""


def normalize_text_answer(x: str) -> str:
    x = str(x).strip()
    x = x.replace("$", "")
    x = re.sub(r"\\text\{([^}]*)\}", r"\1", x)
    x = x.replace("\\,", "").replace(" ", "")
    x = x.rstrip(".。")
    return x


NUMBER_TOKEN_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def _normalize_number(x: str) -> str:


    x = re.sub(r"\\text\{[^}]*\}", " ", str(x))
    x = x.replace(",", "").replace("$", "")
    if "/" in x and x.count("/") == 1 and re.fullmatch(r"\s*-?\d+(\.\d+)?\s*/\s*-?\d+(\.\d+)?\s*", x):
        a, b = x.split("/")
        return str(float(a) / float(b))
    tokens = NUMBER_TOKEN_RE.findall(x)
    return tokens[-1] if tokens else ""


def numeric_equal(pred: str, gold: str, tol: float = 1e-6) -> bool:
    try:
        p = _normalize_number(pred)
        g = _normalize_number(gold)
        if "/" in p and p.count("/") == 1:
            a, b = p.split("/")
            pv = float(a) / float(b)
        else:
            pv = float(p)
        if "/" in g and g.count("/") == 1:
            a, b = g.split("/")
            gv = float(a) / float(b)
        else:
            gv = float(g)
        return math.isclose(pv, gv, rel_tol=tol, abs_tol=tol)
    except Exception:
        return False


def symbolic_equal(pred: str, gold: str) -> bool:
    pred = normalize_text_answer(pred)
    gold = normalize_text_answer(gold)
    if pred == gold:
        return True
    if numeric_equal(pred, gold):
        return True
    try:
        from sympy import simplify, sympify
        def clean(s: str) -> str:
            s = s.replace("^", "**")
            s = re.sub(r"\\[dt]frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
            s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
            s = s.replace("\\pi", "pi").replace("\\sqrt", "sqrt")
            return s
        a = sympify(clean(pred))
        b = sympify(clean(gold))
        return bool(simplify(a - b) == 0)
    except Exception:
        return False


def verify_answer(pred_text: str, gold: str, answer_type: str = "math") -> tuple[bool, str]:
    pred = extract_final_answer(pred_text)
    if answer_type == "number":
        ok = numeric_equal(pred, gold)
    elif answer_type == "choice":
        p = re.sub(r"[^A-D]", "", pred.upper())
        g = re.sub(r"[^A-D]", "", str(gold).upper())
        ok = bool(p and g and p[-1] == g[-1])
    else:
        ok = symbolic_equal(pred, gold)
    return ok, pred
