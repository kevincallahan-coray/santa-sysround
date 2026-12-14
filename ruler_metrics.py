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


def mmlu_paper_answer(pred: str):
    """arXiv 2605.01910, Table 24: look at the text after the last newline and take the
    first A-D there; if none, scan the final 10 whitespace-separated tokens right to
    left.  The paper says "first capital A-D (case-insensitive)", which read literally
    would take the "A" of "Answer: B"; we take standalone letters only (word
    boundaries, so "(B)", "B.", "**B**" count), upper case, plus a last line that is
    a single lower-case letter."""
    text = pred.rstrip()
    last = text.rsplit("\n", 1)[-1].strip()
    if re.fullmatch(r"[\W_]*[a-dA-D][\W_]*", last):
        return re.search(r"[a-dA-D]", last).group().upper()
    m = re.search(r"\b([A-D])\b", last)
    if m:
        return m.group(1)
    for t in reversed(text.split()[-10:]):
        if re.fullmatch(r"[\W_]*[A-D][\W_]*", t):
            return re.search(r"[A-D]", t).group()
    return None


def fwe_paper_score(pred: str, refs) -> float:
    """arXiv 2605.01910, Table 25: gold words present in the output (case-insensitive
    set match against the output's words), divided by 3."""
    words = set(re.findall(r"[a-z0-9]+", pred.lower()))
    gold = {str(r).lower() for r in refs}
    return len(gold & words) / 3.0 if gold else 0.0


def niah_mv_paper_score(pred: str, refs) -> float:
    """arXiv 2605.01910, Table 25: the first four unique integers in the output;
    credit = (# of them in the gold set) / 4.  List markers at the start of a line
    ("1.", "2)") are not counted: Llama answers as a numbered list, and counting the
    markers would cap dense at ~50%, far from the paper's dense 98.35."""
    first = []
    body = re.sub(r"(?m)^\s*\d+[.)]\s+", "", pred)
    for n in re.findall(r"\d+", body):
        if n not in first:
            first.append(n)
        if len(first) == 4:
            break
    gold = {str(r).strip() for r in refs}
    return sum(n in gold for n in first) / 4.0 if gold else 0.0


def score_prediction(pred: str, refs, metric: str) -> float:
    if metric == "fwe_paper":
        return fwe_paper_score(pred, refs)
    if metric == "niah_mv_paper":
        return niah_mv_paper_score(pred, refs)
    if metric == "gsm8k_paper":
        ans = gsm8k_paper_answer(pred)
        if ans is None or not refs:
            return 0.0
        return 1.0 if abs(float(ans) - float(str(refs[0]).replace(",", ""))) < 1e-6 else 0.0
    if metric == "mmlu_paper":
        ans = mmlu_paper_answer(pred)
        return 1.0 if ans is not None and refs and ans == str(refs[0]).strip().upper() else 0.0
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


def metric_for_task(task: str, style: str = "ruler") -> str:
    """style="paper" uses arXiv 2605.01910's Table 25 rules for fwe and niah_multivalue
    (qa is the same case-insensitive substring match either way)."""
    if style == "paper" and task == "fwe":
        return "fwe_paper"
    if style == "paper" and task == "niah_multivalue":
        return "niah_mv_paper"
    if task in {"qa_1", "qa_2"}:
        return "part"
    if task in {"fwe", "niah_multivalue"}:
        return "all"
    if task in ("gsm8k", "gsm8k_paper", "mmlu_paper"):
        return task
    raise ValueError(f"Unsupported task for this first experiment: {task}")


def score_records(records, task: str) -> float:
    metric = metric_for_task(task)
    vals = [score_prediction(r.get("pred", r.get("generation", "")), r.get("outputs", []), metric) for r in records]
    return 100.0 * sum(vals) / len(vals) if vals else 0.0
