"""CPU checks for GSM8K scoring and prompt building (no model needed)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from prepare_gsm8k import gold, messages, solution  # noqa: E402
from ruler_metrics import gsm8k_answer, metric_for_task, score_prediction  # noqa: E402


def test_extract():
    assert gsm8k_answer("so 3+4=7.\nThe final answer is 18.") == "18"
    assert gsm8k_answer("The final answer is $1,250.") == "1250"
    assert gsm8k_answer("The final answer is: -3.5") == "-3.5"
    assert gsm8k_answer("first 5, then the final answer is 6, wait: The final answer is 7.") == "7"
    assert gsm8k_answer("no marker, total 42 apples") == "42"
    assert gsm8k_answer("nothing") is None


def test_score():
    m = metric_for_task("gsm8k")
    assert score_prediction("The final answer is 18.", ["18"], m) == 1.0
    assert score_prediction("The final answer is 18.00", ["18"], m) == 1.0
    assert score_prediction("The final answer is 1,000", ["1000"], m) == 1.0
    assert score_prediction("The final answer is 17.", ["18"], m) == 0.0
    assert score_prediction("I don't know", ["18"], m) == 0.0


def test_prompt():
    ans = "She has 3+2=<<3+2=5>>5 eggs.\nSo 5*2=<<5*2=10>>10 dollars.\n#### 1,010"
    assert gold(ans) == "1010"
    assert solution(ans) == "She has 3+2=5 eggs.\nSo 5*2=10 dollars.\nThe final answer is 1010."
    train = [{"question": f"q{i}", "answer": f"s{i}\n#### {i}"} for i in range(10)]
    msgs = messages(train, "Q?", 8)
    assert len(msgs) == 17 and msgs[-1]["content"].endswith("Q?") and msgs[1]["role"] == "assistant"


if __name__ == "__main__":
    for f in (test_extract, test_score, test_prompt):
        f()
    print("gsm8k tests ok")
