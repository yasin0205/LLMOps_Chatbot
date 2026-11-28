# =====================================================================
# WHAT THIS SCRIPT DOES
# It measures the NOISE of your evaluation, and saves it in thresholds.json.
#
# WHY?
#   The scores come from LLMs (the app's LLM and the judge LLM), so even with the SAME settings, two runs
#   give slightly different scores. Example: faithfulness is 0.91 in one run and 0.88 in the next, with
#   nothing changed. If a new experiment scores 0.90 against a champion with 0.88, is that a real improvement
#   or only noise? To decide, you first need to know how big the noise is.
#   This script computes it: the STANDARD DEVIATION of each metric across several identical runs.
#   A challenger should beat the champion by MORE than this number before you believe it is better.
#
# FLOW OF THE WHOLE SYSTEM
#
#   STEP 0  (before this script, by hand) run execute_experiment_pipeline.py several times, 5 to 10, with
#           IDENTICAL settings in params.yaml and the same golden dataset. Switch on the line
#              mlflow.set_tag("phase", "noise_threshold")
#           in that pipeline (it is commented out there), so these runs get the tag phase = noise_threshold.
#      |
#      v
#   STEP 1  dagshub.init(...) + mlflow.set_tracking_uri(...)     connect to the MLflow server on DagsHub
#      |    get_experiment_by_name("rag-app")                    find the experiment id
#      v
#   STEP 2  get_metrics_from_runs("noise_threshold", experiment_id)    (from mlflow_utils.py)
#      |    -> a list with one dict per run:  [{"Faithfulness": 0.91, ...}, {"Faithfulness": 0.88, ...}, ...]
#      v
#   STEP 3  calculate_noise_threshold(all_metrics)
#      |    -> the standard deviation of each metric across the runs:  {"Faithfulness": 0.02, ...}
#      v
#   STEP 4  print(stds) and save_thresholds(THRESH_PATH, stds)
#           -> thresholds.json   {"noise_thresholds": {...}, "historical_thresholds": ...}
#
#   LATER: the regression / promotion gate (a step I have not seen) can compare a challenger with the champion
#   metric by metric, and count a change as real only when it is bigger than the noise threshold of that metric.
#
# WHERE THIS FITS IN THE PROJECT
#   execute_experiment_pipeline.py (the runs) -> mlflow_utils.py (finding runs) -> THIS SCRIPT (noise numbers)
#   -> the promotion gates (champion / challenger decision).
#
# THINGS TO KNOW
#   - The noise runs must have the SAME settings and the SAME goldens. If anything differs, the standard deviation
#     measures that difference too, and the noise number is too big.
#   - You need at least 2 runs (the calculation divides by n - 1). 5 to 10 runs give a more stable number.
#   - Those noise runs also get stage = challenger. The pre-flight step of the pipeline removes the old challenger
#     tag before each new run, so only the last run keeps it. Clear it (reject_challenger) before a real comparison.
#   - Everything at the bottom of this file runs when the file is IMPORTED (see the note there).
# =====================================================================

# dagshub = connects MLflow to your DagsHub repository (the hosted MLflow server)
import dagshub
# mlflow = the experiment tracking library
import mlflow
# get_metrics_from_runs = returns the metrics of every run that has a given "phase" tag (see mlflow_utils.py)
from utils.mlflow_utils import get_metrics_from_runs
# numpy = fast maths on tables of numbers (used for the standard deviation)
import numpy as np
# Path gives a clean, cross-platform way to work with files and folders
from pathlib import Path
# json reads and writes the thresholds file
import json

# __file__ = this script's path. .parent = go up one folder. Two .parent in a row means two folders up.
# With the file at <root>/src/compute_noise_thresholds.py, two parents up is the project root <root>.
# (If the file sits one folder deeper, for example src/<folder>/, two parents up is src/ and thresholds.json
#  is written there. After the first run, check where thresholds.json appeared.)
ROOT_DIR = Path(__file__).parent.parent
THRESH_PATH = ROOT_DIR / "thresholds.json"


# =====================================================================
# SAVING THE THRESHOLDS
# =====================================================================

# Writes thresholds.json with the NEW noise thresholds, and keeps the old historical_thresholds if the file exists.
# json_path             -> the file to write. It must be a Path (the code calls .exists()).
# stds                  -> the dict {metric name: standard deviation} to save as "noise_thresholds"
# historical_thresholds -> only used when the file does NOT exist yet (then it is saved as given, None by default).
#                          If the file exists, this argument is replaced by the value stored in the file.
#                          "historical_thresholds" is a second kind of threshold that another step writes.
#                          This function only carries it over without changing it.
def save_thresholds(json_path, stds, historical_thresholds = None):
    # read thresholds
    if json_path.exists():
        with open(json_path, "r") as file:
            thresholds = json.load(file)
            # (noise_thresholds is read but never used: the old noise values are simply replaced below)
            noise_thresholds = thresholds.get("noise_thresholds")
            # .get(key) returns None if the key is missing, instead of raising an error
            historical_thresholds = thresholds.get("historical_thresholds")
            
    # new thresholds
    new_thresholds = {}
    new_thresholds["noise_thresholds"] = stds
    new_thresholds["historical_thresholds"] = historical_thresholds
    
    # save thresholds    
    # indent=4 -> writes the json in a readable layout, with 4 spaces per level.
    # The file then looks like:
    #   {
    #       "noise_thresholds": {"Faithfulness": 0.02, "Contextual Recall": 0.03, ...},
    #       "historical_thresholds": null
    #   }
    with open(json_path, "w") as file:
        json.dump(new_thresholds, file, indent=4)
        


# =====================================================================
# CALCULATING THE NOISE
# =====================================================================

# Turns a list of runs into the standard deviation of each metric.
# metrics -> a list with one dict per run: {metric name: the run's score}
# returns -> {metric name: standard deviation across the runs}
def calculate_noise_threshold(metrics: list[dict[str, float]]):
    all_metrics = []
    
    # one row of values per run
    for metric in metrics:
        metric_names = list(metric.keys())
        metric_values = list(metric.values())
        all_metrics.append(metric_values)
    
    
    # matrix: a table with one ROW per run and one COLUMN per metric
    matrix = np.array(all_metrics)
    # np.std(matrix, axis=0, ddof=1):
    #   axis=0 -> go down each column, so you get one number per metric (axis=1 would give one per run)
    #   ddof=1 -> divide by (n - 1) instead of n. This is the SAMPLE standard deviation, the right one when you
    #             estimate the noise from a few runs. (ddof=0 is the population version, a bit smaller.)
    # .tolist() -> turns numpy numbers into normal Python numbers, which json can save.
    stds = np.std(matrix, axis=0, ddof=1).tolist()
    
    # pair each metric name with its standard deviation: {"Faithfulness": 0.02, ...}
    return {key: val for key, val in zip(metric_names, stds)}
# NOTES:
#   - The values are put in a row in the order of each run's dict, and the names are taken from the LAST run only.
#     This is right only if every run has the same metrics in the same order. If one run is missing a metric
#     (for example it failed on it), the rows have different lengths and numpy raises an error, or the names
#     do not match their columns. A safer way builds every row by metric name:
#         names = sorted(set.intersection(*[set(m) for m in metrics]))     # metrics that every run has
#         matrix = np.array([[m[name] for name in names] for m in metrics])
#         stds = np.std(matrix, axis=0, ddof=1).tolist()
#         return dict(zip(names, stds))
#   - With only ONE run, ddof=1 divides by zero and the result is nan (numpy prints a warning).
#   - With NO run found (no run has the tag), the loop never runs, so metric_names does not exist and the last
#     line fails with an UnboundLocalError. In that case check that Step 0 was done and the tag was set.


# =====================================================================
# THE SCRIPT (runs at the top level, no __main__ guard)
# =====================================================================
# NOTE: because there is no  if __name__ == "__main__":  here, importing this file from another script also
# connects to DagsHub, searches the runs and overwrites thresholds.json. If a gate script ever imports
# save_thresholds or calculate_noise_threshold from here, put the lines below inside that guard.

# initialize dagshub and mlflow
# dagshub.init(...) connects to a DagsHub repository and sets MLflow up for it (login on first use).
# NOTE: 'himanshu1703' / 'llmops-rag-app' must be your own DagsHub account and repository (or one you can write to).
dagshub.init(repo_owner='yasin0205', repo_name='LLMOps_Chatbot', mlflow=True)
    
# set the tracking server
# The server address. dagshub.init(mlflow=True) already sets it, so this repeats it.
mlflow.set_tracking_uri("https://dagshub.com/yasin0205/LLMOps_Chatbot.mlflow")

# get_experiment_by_name(name) -> the experiment object (None if the name does not exist); .experiment_id is its id.
experiment_id = mlflow.get_experiment_by_name("rag-app").experiment_id
print(f"experiment_id = {experiment_id}")
# get the metrics across noise thresh runs
# One dict per run that has the tag phase = noise_threshold: [{metric: value}, {metric: value}, ...]
all_metrics = get_metrics_from_runs(tag_name="noise_threshold",
                      experiment_id=experiment_id)
print(f"Found {len(all_metrics)} runs with the tag phase = noise_threshold")
# the standard deviation of each metric across those runs
stds = calculate_noise_threshold(all_metrics)
print(f"Noise thresholds (standard deviation of each metric across the runs): {stds}")
# show the result, then save it to thresholds.json
print(stds)
save_thresholds(THRESH_PATH, stds)

# Run this file with:  uv run python src/compute_noise_thresholds.py   (use the real path of the file)
