# =====================================================================
# WHAT THIS FILE DOES
# It is the REGRESSION GATE, written as pytest tests.
# Question it answers: "Did the new run (the challenger) get WORSE than the current best run (the champion)
# on any metric, by more than the normal noise?"
# If a metric is worse by more than the allowed tolerance, that test fails, and the challenger should not replace
# the champion.
#
# THE RULE (for every metric)
#   allowed drop  = MULTIPLIER x noise threshold        (noise threshold = standard deviation from thresholds.json)
#   lower bound   = champion score - allowed drop
#   the test passes when   challenger score >= lower bound
#   Example: champion faithfulness 0.90, noise 0.02, MULTIPLIER 2 -> lower bound 0.86. A challenger with 0.87 passes, 0.85 fails.
#   Why a tolerance? Scores move a little by chance (see compute_noise_thresholds.py). A tiny drop is not a real regression.
#
# FLOW OF THE WHOLE SYSTEM
#
#   execute_experiment_pipeline.py      a new run finishes and is tagged stage = challenger
#      |
#      v
#   pytest tests/test_regression.py     (this file)
#      |  at COLLECTION time (module level, before any test runs):
#      |    1. dagshub.init + set_tracking_uri       connect to the MLflow server
#      |    2. find the experiment "rag-app"
#      |    3. challenger metrics   <- the run tagged stage = challenger
#      |    4. noise thresholds     <- thresholds.json  ("noise_thresholds")
#      |    5. champion metrics     <- the run tagged stage = champion
#      |  then the tests:
#      |    test_similar_metric_names      both runs must have the same metrics
#      |    test_regression_on_metrics     one test PER metric (parametrize), each checks the rule above
#      v
#   all pass -> no regression found      any fail -> the failing metrics are named in the output
#
#   Then (these steps are NOT in this file; I have not seen what calls them):
#   passes everything (this file and test_promotion.py) -> promote_challenger(experiment_id)  (mlflow_utils.py)
#   fails                                               -> reject_challenger(experiment_id)
#
# WHERE THIS FITS IN THE PROJECT
#   pipeline (the runs) -> compute_noise_thresholds.py (the noise numbers, thresholds.json)
#   -> test_regression.py and test_promotion.py (the two gates) -> promote or reject.
#
# HOW TO RUN IT
#   uv run pytest tests/test_regression.py -v          (-v lists every test; -x stops at the first failure)
#   The imports below (utils.mlflow_utils) need src on the Python path. Set it for pytest in pyproject.toml:
#       [tool.pytest.ini_options]
#       pythonpath = ["src"]
#   pytest ends with a non-zero exit code when a test fails, so a CI job (for example GitHub Actions) can use it as a gate.
#
# THINGS TO KNOW
#   - The connection and the lookups at the module level run when pytest COLLECTS the file. If there is no champion,
#     no challenger or no connection, you get a collection ERROR (not a normal test failure). A missing champion or
#     challenger raises the "expected exactly 1 run" error from mlflow_utils.py.
#   - The DagsHub repo below is yasin0205/LLMOps_Chatbot. test_promotion.py and the other scripts still use
#     himanshu1703/llmops-rag-app. Every script must point to the SAME repo, or one gate reads runs that the other never sees.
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
# With the file at <root>/tests/test_regression.py, two parents up is the project root <root>,
# where thresholds.json is written by the compute_*_thresholds.py scripts.
ROOT_DIR = Path(__file__).parent.parent
threshold_values_path = ROOT_DIR / "thresholds.json"

# How many noise thresholds a metric may DROP before the test fails. 2 means "twice the standard deviation".
# Higher = more forgiving (fewer false alarms, but real small regressions can slip through).
# Lower = stricter (more false alarms from pure noise).
# 0 would mean no drop at all is allowed.
# NOTE: a metric whose noise threshold is 0 (all noise runs had the same score) gets a tolerance of 0, so any tiny drop fails.
# The scores are rounded to 2 decimals when they are logged, so the comparisons work in steps of 0.01.
MULTIPLIER = 2


# Reads one kind of threshold from thresholds.json and returns it as a dict {metric name: number}.
# thresholds_type -> which key of the file to read. Only "noise_thresholds" is used in this file.
# thresholds_path -> the json file (a Path or a string)
# NOTE: if the file does not exist, the function returns None (it has no else branch), and the code below then fails
# with "argument of type 'NoneType' is not iterable". The same happens if the stored value is null,
# which is what the file holds before compute_noise_thresholds.py has run.
def load_thresholds(thresholds_type: Literal["noise_thresholds"], thresholds_path: Path | str) -> dict:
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


# TEST 2: one test per metric. It checks that the challenger did not drop below champion - tolerance.
# @pytest.mark.parametrize(argnames, argvalues) -> runs the same test function once for each value in argvalues.
#   argnames  -> the name of the function argument that receives the value ("metric")
#   argvalues -> the list of values: here every metric name, so there is one test per metric
#   ids=[...] (extra) -> custom names for the test cases; by default pytest uses the metric name itself
# In the output you see test_regression_on_metrics[Faithfulness], test_regression_on_metrics[Contextual Recall], ...
# so a failure tells you at once which metric regressed. (Run one metric only with:  pytest -k Faithfulness)
@pytest.mark.parametrize(argnames="metric",
                         argvalues=latest_metrics_names)
def test_regression_on_metrics(metric: str):

    # pytest.fail(message) -> fails this test with the message. A metric without a noise threshold means
    # thresholds.json is out of date (for example a metric was added after the noise numbers were computed).
    if metric not in noise_thresholds:
        pytest.fail(f"No noise threshold for metric {metric!r}; thresholds.json and the eval metrics are out of sync")

    # NOTE: this variable already holds MULTIPLIER x noise (the allowed drop), not the plain noise number.
    noise_threshold = MULTIPLIER * noise_thresholds[metric]
    champion_value = champion_metrics[metric]
    latest_value = latest_metrics[metric]

    # the lowest score the challenger may have
    lower_bound = champion_value - noise_threshold
    # NOTE on the message: noise({noise_threshold:.4f}) shows the value that is ALREADY multiplied by MULTIPLIER,
    # so the message reads "2 * noise(0.0400)" when the real noise is 0.0200. The comparison itself is correct.
    assert latest_value >= lower_bound, (
        f"Metric {metric!r} regressed: challenger={latest_value:.4f} < "
        f"champion={champion_value:.4f} - {MULTIPLIER} * noise({noise_threshold:.4f}) = {lower_bound:.4f}"
    )