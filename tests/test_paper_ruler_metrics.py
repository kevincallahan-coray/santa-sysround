"""Paper-style RULER scoring (arXiv 2605.01910, Table 25)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ruler_metrics import metric_for_task, score_prediction  # noqa: E402

fwe = metric_for_task("fwe", "paper")
assert fwe == "fwe_paper"
gold = ["xqzi", "plemt", "aorbu"]
assert score_prediction("Answer: The top words are: xqzi, plemt, aorbu.", gold, fwe) == 1.0
assert abs(score_prediction("XQZI and aorbu", gold, fwe) - 2 / 3) < 1e-9
# Word match, not substring: "plemts" is not "plemt".
assert abs(score_prediction("xqzi plemts", gold, fwe) - 1 / 3) < 1e-9
assert metric_for_task("fwe") == "all"                       # default unchanged

nm = metric_for_task("niah_multivalue", "paper")
g = ["1234567", "7654321", "1111111", "2222222"]
assert score_prediction("1234567, 7654321, 1111111, 2222222", g, nm) == 1.0
# Only the first four unique integers count, repeats skipped.
assert score_prediction("1234567 1234567 9 8 7 2222222", g, nm) == 0.25
assert score_prediction("9999999 7654321", g, nm) == 0.25
assert score_prediction("none", g, nm) == 0.0
# Numbered-list markers are skipped.
assert score_prediction(":\n\n1. 1234567\n2. 7654321\n3. 1111111\n4. 2222222", g, nm) == 1.0
assert score_prediction("1. 1234567\n2. 3\n", g, nm) == 0.25

qa = metric_for_task("qa_1", "paper")
assert qa == "part"
assert score_prediction("It was Denver Broncos.", ["Denver Broncos", "Broncos"], qa) == 1.0
print("paper ruler metric tests ok")
