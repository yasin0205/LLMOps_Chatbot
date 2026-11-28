# =====================================================================
# WHAT THIS FILE DOES
# It is the PROMOTION GATE, written as pytest tests.
# Question it answers: "Is the new run (the challenger) good enough to REPLACE the current best run (the champion)?"
# The regression gate (test_regression.py) only asks "is anything clearly worse?". This gate also asks for a
# majority of metrics that are at least as good.
#
# THE RULE (a "majority vote" over the metrics)
#   For every metric, compare the challenger with the champion:
#       delta     = challenger score - champion score
#       tolerance = NOISE_MULTIPLIER x noise threshold          (noise threshold = standard deviation from thresholds.json)
#       BETTER    delta >= 0                       the challenger is equal or better
#       NOISE     -tolerance <= delta < 0          a bit worse, but within the normal noise
#       FAIL      delta < -tolerance               clearly worse than the noise allows
#   The challenger is promoted only when BOTH are true:
#       1. no metric is FAIL
#       2. at least MIN_METRICS_TO_PASS metrics are BETTER (4 of your 7 metrics)
#   Example with 7 metrics: 4 BETTER + 3 NOISE passes. 3 BETTER + 4 NOISE fails (not enough better ones).
#   One FAIL fails the gate, however many other metrics improved.
#
# FLOW OF THE WHOLE SYSTEM
#
#   execute_experiment_pipeline.py      a new run finishes and is tagged stage = challenger
#      |
#      v
#   pytest tests/test_promotion.py      (this file)
#      |  at COLLECTION time (module level, before any test runs):
#      |    1. dagshub.init + set_tracking_uri       connect to the MLflow server
#      |    2. find the experiment "rag-app"
#      |    3. challenger metrics   <- the run tagged stage = challenger
#      |    4. noise thresholds     <- thresholds.json  ("noise_thresholds")
#      |    5. champion metrics     <- the run tagged stage = champion
#      |  then the tests:
#      |    test_similar_metric_names        both runs must have the same metrics
#      |    test_promotion_majority_vote     the rule above, with one line of detail per metric
#      v
#   passes -> the challenger deserves to be promoted      fails -> the message shows the detail of every metric
#
#   Then (these steps are NOT in this file; I have not seen what calls them):
#   passes -> promote_challenger(experiment_id)   champion becomes archived, challenger becomes champion
#   fails  -> reject_challenger(experiment_id)    the challenger tag is removed, the champion stays
#
# WHERE THIS FITS IN THE PROJECT
#   pipeline (the runs) -> compute_noise_thresholds.py (the noise numbers, thresholds.json)
#   -> test_regression.py and THIS FILE (the two gates) -> promote or reject.
#
# HOW TO RUN IT
#   uv run pytest tests/test_promotion.py -v           (-v shows the test names; add -s to see prints)
#   The imports below (utils.mlflow_utils) need src on the Python path. Set it for pytest in pyproject.toml:
#       [tool.pytest.ini_options]
#       pythonpath = ["src"]
#   pytest ends with a non-zero exit code when a test fails, so a CI job (for example GitHub Actions) can use it as a gate.
#
# THINGS TO KNOW
#   - A challenger that is EXACTLY equal to the champion counts as BETTER on every metric, so it passes the vote.
#     Scores are rounded to 2 decimals when they are logged, so exact ties are common. If you want a promotion to need a real
#     improvement, also require that at least one metric has  delta > tolerance.
#   - The "no FAIL" rule here is the same check as test_regression.py (same multiplier, same noise numbers). It is repeated on
#     purpose so this file can be run alone.
#   - historical_thresholds (from compute_historical_thresholds.py) are not used in this file or in test_regression.py.
#   - The connection and the lookups at the module level run when pytest COLLECTS the file. If there is no champion,
#     no challenger or no connection, you get a collection ERROR (not a normal test failure).
#   - The DagsHub repo below is himanshu1703/llmops-rag-app. test_regression.py uses yasin0205/LLMOps_Chatbot.
#     Every script must point to the SAME repo, or one gate reads runs that the other never sees.
# =====================================================================

# pytest = the test framework (it finds files named test_*.py and functions named test_*)
import pytest
# Path gives a clean, cross-platform way to work with files and folders
from pathlib import Path
# json reads the thresholds file
import json
# mlflow = the experiment tracking library
import mlflow
# dagshub = connects MLflow to your DagsHub repository (the hosted MLflow server)
import dagshub
# helpers and constants from mlflow_utils.py:
#   get_run_by_stage / get_metrics_from_stage -> the run (or its metrics) that has a given stage tag
#   CHAMPION, CHALLENGER                      -> the stage names "champion" and "challenger"
from utils.mlflow_utils import get_metrics_from_stage, get_run_by_stage, CHAMPION, CHALLENGER
# Literal = a type hint meaning "exactly one of these values"
from typing import Literal

# __file__ = this file's path. .parent = go up one folder. Two .parent in a row means two folders up.
# With the file at <root>/tests/test_promotion.py, two parents up is the project root <root>,
# where thresholds.json is written by the compute_*_thresholds.py scripts.
ROOT_DIR = Path(__file__).parent.parent
threshold_values_path = ROOT_DIR / "thresholds.json"

# NOISE_MULTIPLIER -> how many noise thresholds a metric may DROP and still count as "within noise". 2 = twice the standard deviation.
#   Higher = more forgiving. Lower = stricter. (Same meaning as MULTIPLIER in test_regression.py; keep the two equal.)
#   A metric whose noise threshold is 0 gets a tolerance of 0, so any drop is a FAIL.
# MIN_METRICS_TO_PASS -> how many metrics must be BETTER (equal or higher) for the promotion. 4 of 7 is a simple majority.
#   Keep it in line with the number of metrics: if you add or remove metrics, check this number again.
NOISE_MULTIPLIER = 2
MIN_METRICS_TO_PASS = 4


# Reads one kind of threshold from thresholds.json and returns it as a dict {metric name: number}.
# thresholds_type -> which key of the file to read: "noise_thresholds" (used here) or "historical_thresholds"
# thresholds_path -> the json file (a Path or a string)
# NOTE: if the file does not exist, the function returns None (it has no else branch). Then noise_thresholds[metric]
# below fails with a TypeError. The same happens if the stored value is null, which is what the file holds before
# compute_noise_thresholds.py has run.
def load_thresholds(thresholds_type: Literal["noise_thresholds", "historical_thresholds"], thresholds_path: Path | str) -> dict:
    if isinstance(thresholds_path, str):
            thresholds_path= Path(thresholds_path)

    if thresholds_path.exists():
        with open(thresholds_path, "r") as file:
            thresholds = json.load(file)[thresholds_type]
            return thresholds


# initialize dagshub and mlflow
# dagshub.init(...) connects to a DagsHub repository and sets MLflow up for it (login on first use).
dagshub.init(repo_owner='yasin0205', repo_name='LLMOps_Chatbot', mlflow=True)
    
# set the tracking server
# The server address. dagshub.init(mlflow=True) already sets it, so this repeats it.
mlflow.set_tracking_uri("https://dagshub.com/yasin0205/LLMOps_Chatbot.mlflow")

# get_experiment_by_name(name) -> the experiment object (None if the name does not exist); .experiment_id is its id.
experiment_id = mlflow.get_experiment_by_name("rag-app").experiment_id

# the metrics of the new run: {metric name: score}. get_run_by_stage raises an error unless exactly one challenger exists.
# (get_metrics_from_stage(CHALLENGER, experiment_id) would return the same thing.)
latest_metrics = get_run_by_stage(CHALLENGER, experiment_id).data.metrics

# the noise thresholds {metric name: standard deviation}, from thresholds.json
noise_thresholds = load_thresholds(thresholds_type="noise_thresholds",
                                   thresholds_path=threshold_values_path)

# the metrics of the current best run
champion_metrics = get_metrics_from_stage(stage_name=CHAMPION,
                                          experiment_id=experiment_id)


# the metric names of each run, as lists (the order of the list is the order MLflow returned them)
champion_metrics_names = list(champion_metrics.keys())
latest_metrics_names = list(latest_metrics.keys())


# TEST 1: both runs must have the same metrics, or the comparison is not fair.
# NOTES:
#   - The two lists are compared with ==, so the ORDER must also match. The same metrics in a different order
#     would fail. Comparing sets (set(a) == set(b)) checks only the names.
#   - The `if not ...: pytest.exit(...)` line can never run: when the names differ, the assert above it already raised.
#     To stop the whole pytest session when the metrics differ, put pytest.exit(reason="...") FIRST (without the assert),
#     or use  pytest.fail("...")  to fail only this test.
def test_similar_metric_names():
    assert champion_metrics_names == latest_metrics_names, "comparison metrics different, use same metrics for comparison only"
    if not champion_metrics_names == latest_metrics_names:
        pytest.exit(reason="Comparison metrics are different")


# TEST 2: the majority vote. One test for all metrics, with a detail line for every metric in the failure message.
def test_promotion_majority_vote():
    # one text line per metric, collected to build the message
    verdicts = []
    # how many metrics are BETTER (equal or higher than the champion)
    better_or_equal_count = 0
    # the names of the metrics that are FAIL (worse than the tolerance allows)
    tolerance_breaches = []

    for metric in latest_metrics_names:
        # NOTE: noise_thresholds[metric] raises a KeyError if thresholds.json has no number for this metric
        # (test_regression.py checks this first and fails with a clear message).
        stage_value = champion_metrics[metric]
        latest_value = latest_metrics[metric]
        tolerance = NOISE_MULTIPLIER * noise_thresholds[metric]
        delta = latest_value - stage_value

        # BETTER: equal or higher. A tie counts.
        is_better_or_equal = delta >= 0
        # within tolerance: not lower than champion - tolerance
        is_within_tolerance = delta >= -tolerance

        if is_better_or_equal:
            better_or_equal_count += 1
        if not is_within_tolerance:
            tolerance_breaches.append(metric)

        # one word per metric: BETTER, NOISE (worse but within tolerance) or FAIL
        status = "BETTER" if is_better_or_equal else "NOISE" if is_within_tolerance else "FAIL"
        # f-string formats: {metric!r} prints the name with quotes, {x:.4f} prints 4 decimals, {delta:+.4f} adds a + or - sign
        verdicts.append(
            f"  [{status}] {metric!r}: latest={latest_value:.4f} champion={stage_value:.4f} "
            f"delta={delta:+.4f} tolerance=+/-{tolerance:.4f}"
        )

    total = len(latest_metrics_names)
    # the detail lines joined into one text block, shown in the failure message
    detail = "\n".join(verdicts)

    # CONDITION 1: no metric may be FAIL.
    # assert condition, message -> the test fails with the message when the condition is False.
    assert not tolerance_breaches, (
        f"Promotion gate failed: metric(s) {tolerance_breaches} regressed beyond their noise "
        f"tolerance.\nPer-metric detail:\n{detail}"
    )
    # CONDITION 2: at least MIN_METRICS_TO_PASS metrics must be BETTER (equal or higher).
    assert better_or_equal_count >= MIN_METRICS_TO_PASS, (
        f"Promotion gate failed: {better_or_equal_count}/{total} metrics better-than-or-equal-to "
        f"champion (need >= {MIN_METRICS_TO_PASS}/{total}); remaining metrics must still fall "
        f"within noise tolerance.\nPer-metric detail:\n{detail}"
    )