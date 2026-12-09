"""CPU checks for the token Sampler (run_sysround.py) and the paper GSM8K grader.

The Sampler is pulled out of run_sysround.py by source, so these run without
transformers installed.
"""
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ruler_metrics import gsm8k_paper_answer, score_prediction  # noqa: E402

_src = (ROOT / "run_sysround.py").read_text(encoding="utf-8")
_ns = {"torch": torch}
exec(_src[_src.index("class Sampler"):_src.index("@torch.inference_mode()\ndef greedy")], _ns)
Sampler = _ns["Sampler"]


def test_greedy_is_argmax():
    lg = torch.tensor([0.1, 2.0, -1.0, 1.5])
    assert Sampler()(lg) == 1


def test_repetition_penalty():
    # token 1 is in the prompt: 2.0 / 2 = 1.0 < 1.5, so greedy moves to token 3
    s = Sampler(0.0, 1.0, 2.0, torch.tensor([[1]]), 4, device="cpu")
    assert s(torch.tensor([0.1, 2.0, -1.0, 1.5])) == 3
    # negative logits are multiplied: token 0 seen, -1 * 2 = -2 < -1.5
    s = Sampler(0.0, 1.0, 2.0, torch.tensor([[0]]), 3, device="cpu")
    assert s(torch.tensor([-1.0, -1.5, -3.0])) == 1
    # generated tokens are added to the seen set
    s = Sampler(0.0, 1.0, 2.0, torch.tensor([[2]]), 3, device="cpu")
    assert s(torch.tensor([1.0, 0.9, 0.0])) == 0
    assert s(torch.tensor([1.0, 0.9, 0.0])) == 1


def test_top_p_support_and_seed():
    lg = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    # top_p 0.75: smallest prefix with mass >= 0.75 is {0, 1}
    s = Sampler(1.0, 0.75, 1.0, None, None, seed=3, device="cpu")
    draws = [s(lg) for _ in range(3000)]
    assert set(draws) == {0, 1}
    frac0 = draws.count(0) / len(draws)
    assert abs(frac0 - 0.5 / 0.8) < 0.04, frac0
    # top_p 0.8 exactly: {0, 1} has mass 0.8 >= 0.8, so token 2 stays out
    s = Sampler(1.0, 0.8, 1.0, None, None, seed=3, device="cpu")
    assert set(s(lg) for _ in range(2000)) <= {0, 1}
    # same seed, same sequence
    a = Sampler(0.6, 0.95, 1.0, None, None, seed=11, device="cpu")
    b = Sampler(0.6, 0.95, 1.0, None, None, seed=11, device="cpu")
    lg2 = torch.randn(50)
    assert [a(lg2) for _ in range(50)] == [b(lg2) for _ in range(50)]


def test_temperature_sharpens():
    lg = torch.log(torch.tensor([0.6, 0.4]))
    s = Sampler(0.25, 1.0, 1.0, None, None, seed=5, device="cpu")
    frac0 = sum(s(lg) == 0 for _ in range(4000)) / 4000
    want = 0.6 ** 4 / (0.6 ** 4 + 0.4 ** 4)
    assert abs(frac0 - want) < 0.03, (frac0, want)


def test_paper_grader():
    assert gsm8k_paper_answer("Step 1: 3+4=7\nStep 2: 7*2=14\n\n14\n") == "14"
    assert gsm8k_paper_answer("so the total is $1,250.\n1,250") == "1250"
    assert gsm8k_paper_answer("answer:\n-3") == "-3"
    # last line has no number: fall back to the final 25 tokens, first integer there
    assert gsm8k_paper_answer("He has 5 apples and buys 3 more, so 8.\nDone!") == "5"
    assert gsm8k_paper_answer("no numbers here") is None
    assert score_prediction("work\n18", ["18"], "gsm8k_paper") == 1.0
    assert score_prediction("work\n18.5", ["18"], "gsm8k_paper") == 1.0   # first integer token is 18
    assert score_prediction("work\n17", ["18"], "gsm8k_paper") == 0.0
    assert score_prediction("", ["18"], "gsm8k_paper") == 0.0


if __name__ == "__main__":
    for f in (test_greedy_is_argmax, test_repetition_penalty, test_top_p_support_and_seed,
              test_temperature_sharpens, test_paper_grader):
        f()
    print("sampling tests ok")
