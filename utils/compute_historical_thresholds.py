# =====================================================================
# WHAT THIS SCRIPT DOES
# It measures how much your scores VARY ACROSS DIFFERENT PAST RUNS, and saves it in thresholds.json
# as "historical_thresholds". It is the twin of compute_noise_thresholds.py.
#
#   compute_noise_thresholds.py       -> runs with IDENTICAL settings, repeated.
#                                        Their spread is pure noise (LLM randomness) -> "noise_thresholds"
#   compute_historical_thresholds.py  -> runs with DIFFERENT settings (your earlier experiments).
#   (this file)                          Their spread shows how much the scores normally move when you
#                                        change the app -> "historical_thresholds"
#
# HOW THE TWO NUMBERS CAN BE USED (the gate that uses them is a step I have not seen, so this is the likely idea)
#   noise threshold      -> the smallest change you can trust. A difference below it may be luck.
#   historical threshold -> the size of a normal change between experiments. A change far above it is a big move,
#                           and a drop of that size is a reason to be careful.
#
# FLOW OF THE WHOLE SYSTEM
#
#   STEP 0  (before this script, by hand) collect a set of runs from DIFFERENT experiments and give each the tag
#           phase = historical_threshold. Two ways:
#             - in the MLflow web page, add the tag phase = historical_threshold to the runs you want to include, or
#             - run the pipeline with the line  mlflow.set_tag("phase", "historical_threshold")  switched on
#               (it is the commented-out phase line in execute_experiment_pipeline.py).
#      |
#      v
#   STEP 1  dagshub.init(...) + mlflow.set_tracking_uri(...)     connect to the MLflow server on DagsHub
#      |    get_experiment_by_name("rag-app")                    find the experiment id
#      v
#   STEP 2  get_metrics_from_runs("historical_threshold", experiment_id)    (from mlflow_utils.py)
#      |    -> a list with one dict per run:  [{"Faithfulness": 0.91, ...}, {"Faithfulness": 0.84, ...}, ...]
#      v
#   STEP 3  calculate_historical_threshold(all_metrics)
#      |    -> the standard deviation of each metric across those runs:  {"Faithfulness": 0.05, ...}
#      v
#   STEP 4  print(stds) and save_thresholds(THRESH_PATH, stds)
#           -> thresholds.json   {"noise_thresholds": {...}, "historical_thresholds": {...}}
#
# WHERE THIS FITS IN THE PROJECT
#   execute_experiment_pipeline.py (the runs) -> mlflow_utils.py (finding runs)
#   -> compute_noise_thresholds.py and THIS SCRIPT (the two numbers) -> the promotion gates.
#
# HOW IT DIFFERS FROM compute_noise_thresholds.py (the code is almost a copy)
#   1. the tag it searches for:  "historical_threshold"  instead of "noise_threshold"
#   2. the function is called calculate_historical_threshold (the calculation inside is the same)
#   3. save_thresholds mirrors the other one: it REPLACES "historical_thresholds" with the new numbers and KEEPS
#      the stored "noise_thresholds". The two scripts write into the same thresholds.json and keep each other's
#      values, so you can run them in any order.
#   Because the two files are so alike, you could merge them into one script that takes the tag and the key name as arguments.
#
# THINGS TO KNOW
#   - You need at least 2 runs (the calculation divides by n - 1). More runs give a steadier number.
#   - The standard deviation is only meaningful if the runs are comparable: the same golden dataset and the same metrics.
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
# With the file at <root>/src/compute_historical_thresholds.py, two parents up is the project root <root>.
# (If the file sits one folder deeper, for example src/<folder>/, two parents up is src/ and thresholds.json
#  is written there. It must be the SAME file that compute_noise_thresholds.py writes, so keep both scripts in the same folder.)
ROOT_DIR = Path(__file__).parent.parent
THRESH_PATH = ROOT_DIR / "thresholds.json"


# =====================================================================
# SAVING THE THRESHOLDS
# =====================================================================

# Writes thresholds.json with the NEW historical thresholds, and keeps the old noise thresholds if the file exists.
# json_path        -> the file to write. It must be a Path (the code calls .exists()).
# stds             -> the dict {metric name: standard deviation} to save as "historical_thresholds"
# noise_thresholds -> only used when the file does NOT exist yet (then it is saved as given, None by default).
#                     If the file exists, this argument is replaced by the value stored in the file.
def save_thresholds(json_path, stds, noise_thresholds = None):
    # read thresholds
    if json_path.exists():
        with open(json_path, "r") as file:
            thresholds = json.load(file)
            # .get(key) returns None if the key is missing, instead of raising an error
            noise_thresholds = thresholds.get("noise_thresholds")
            # (historical_thresholds is read but never used: the old historical values are simply replaced below)
            historical_thresholds = thresholds.get("historical_thresholds")
            
    # new thresholds
    new_thresholds = {}
    new_thresholds["noise_thresholds"] = noise_thresholds
    new_thresholds["historical_thresholds"] = stds
    
    # save thresholds    
    # indent=4 -> writes the json in a readable layout, with 4 spaces per level.
    # The file then looks like:
    #   {
    #       "noise_thresholds": {"Faithfulness": 0.02, ...},
    #       "historical_thresholds": {"Faithfulness": 0.05, ...}
    #   }
    with open(json_path, "w") as file:
        json.dump(new_thresholds, file, indent=4)
        


# =====================================================================
# CALCULATING THE SPREAD
# =====================================================================

# Turns a list of runs into the standard deviation of each metric.
# metrics -> a list with one dict per run: {metric name: the run's score}
# returns -> {metric name: standard deviation across the runs}
def calculate_historical_threshold(metrics: list[dict[str, float]]):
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
    #             estimate the spread from a limited number of runs. (ddof=0 is the population version, a bit smaller.)
    # .tolist() -> turns numpy numbers into normal Python numbers, which json can save.
    stds = np.std(matrix, axis=0, ddof=1).tolist()
    
    # pair each metric name with its standard deviation: {"Faithfulness": 0.05, ...}
    return {key: val for key, val in zip(metric_names, stds)}
# NOTES (the same as in compute_noise_thresholds.py):
#   - The values are put in a row in the order of each run's dict, and the names are taken from the LAST run only.
#     This is right only if every run has the same metrics in the same order. Older runs often have a different set
#     of metrics (for example from before you added a metric), which makes this more likely for "historical" runs
#     than for noise runs. Then numpy raises an error, or the names do not match their columns.
#     A safer way builds every row by metric name:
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
# save_thresholds or calculate_historical_threshold from here, put the lines below inside that guard.

# initialize dagshub and mlflow
# dagshub.init(...) connects to a DagsHub repository and sets MLflow up for it (login on first use).
# NOTE: 'himanshu1703' / 'llmops-rag-app' must be your own DagsHub account and repository (or one you can write to).
dagshub.init(repo_owner='yasin0205', repo_name='LLMOps_Chatbot', mlflow=True)
    
# set the tracking server
# The server address. dagshub.init(mlflow=True) already sets it, so this repeats it.
mlflow.set_tracking_uri("https://dagshub.com/yasin0205/LLMOps_Chatbot.mlflow")

# get_experiment_by_name(name) -> the experiment object (None if the name does not exist); .experiment_id is its id.
experiment_id = mlflow.get_experiment_by_name("rag-app").experiment_id

# get the metrics across noise thresh runs
# (This comment was copied from the noise script. The tag below is the HISTORICAL one:
#  it returns one dict per run that has the tag phase = historical_threshold: [{metric: value}, ...])
all_metrics = get_metrics_from_runs(tag_name="historical_threshold",
                      experiment_id=experiment_id)

# the standard deviation of each metric across those runs
stds = calculate_historical_threshold(all_metrics)

# show the result, then save it to thresholds.json
print(stds)
save_thresholds(THRESH_PATH, stds)

# Run this file with:  uv run python src/compute_historical_thresholds.py   (use the real path of the file)