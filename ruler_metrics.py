import re


def _clean(text: str) -> str:
    return re.sub(r"[\x00-\x1f]", "\n", text).strip().lower()


_NUM = r"-?\d+(?:\.\d+)?"


def gsm8k_answer(pred: str):
    """Number after the last "final answer is", else the last number in the text."""
    text = pred.replace(",", "")
    m = re.findall(r"final answer is[:\s]*\$?\s*(" + _NUM + ")", text, flags=re.I)
    if m:
        return m[-1]
    nums = re.findall(_NUM, text)
    return nums[-1] if nums else None


_INT = r"-?\d[\d,]*"


def gsm8k_paper_answer(pred: str):
    """arXiv 2605.01910, Table 23: the last non-empty line, else the final 25
    whitespace-separated tokens; take the first integer-looking token there
    (commas allowed, optional leading minus)."""
    lines = [ln for ln in pred.splitlines() if ln.strip()]
    for chunk in ([lines[-1]] if lines else []) + [" ".join(pred.split()[-25:])]:
        m = re.search(_INT, chunk)
        if m:
            return m.group().replace(",", "")
    return None


def score_prediction(pred: str, refs, metric: str) -> float:
    if metric == "gsm8k_paper":
        ans = gsm8k_paper_answer(pred)
        if ans is None or not refs:
            return 0.0
        return 1.0 if abs(float(ans) - float(str(refs[0]).replace(",", ""))) < 1e-6 else 0.0
    if metric == "gsm8k":
        ans = gsm8k_answer(pred)
        if ans is None or not refs:
            return 0.0
        return 1.0 if abs(float(ans) - float(str(refs[0]).replace(",", ""))) < 1e-6 else 0.0
    pred = _clean(pred)
    refs = [str(r).lower() for r in refs]
    if not refs:
        return 0.0
    hits = [1.0 if r in pred else 0.0 for r in refs]
    if metric == "part":
        return max(hits)
    if metric == "all":
        return sum(hits) / len(hits)
    raise ValueError(metric)


def metric_for_task(task: str) -> str:
    if task in {"qa_1", "qa_2"}:
        return "part"
    if task in {"fwe", "niah_multivalue"}:
        return "all"
    if task in ("gsm8k", "gsm8k_paper"):
        return task
    raise ValueError(f"Unsupported task for this first experiment: {task}")


def score_records(records, task: str) -> float:
    metric = metric_for_task(task)
    vals = [score_prediction(r.get("pred", r.get("generation", "")), r.get("outputs", []), metric) for r in records]
    return 100.0 * sum(vals) / len(vals) if vals else 0.0
