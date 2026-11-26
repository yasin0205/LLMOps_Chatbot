# =====================================================================
# WHAT THIS FILE IS
# The helper functions for tracking your experiments in MLflow with a CHAMPION / CHALLENGER scheme.
# execute_experiment_pipeline.py imports two of them (log_run_info, demote_stale_challengers);
# the promotion steps use the rest.
#
# THE IDEA
#   Every experiment run gets a tag called "stage". The tag says what role the run has:
#     champion   -> the reigning best run (the setup you currently trust)
#     challenger -> the NEW run that is being tested against the champion
#     archived   -> a former champion that was replaced
#   Rules (invariants): there is EXACTLY ONE champion and AT MOST ONE challenger at any time.
#
# THE LIFE CYCLE
#
#   you change params.yaml and run execute_experiment_pipeline.py
#      |
#      |  pre-flight:  demote_stale_challengers()   removes the tag from any old challenger
#      |  the run:     logs params, metrics, artifacts, then sets stage=challenger
#      |  afterwards:  log_run_info()               appends the run id and name to historical_runs.json
#      v
#   the gate (a separate step; I have not seen it) compares the two runs:
#      get_metrics_from_stage(CHALLENGER, ...)  versus  get_metrics_from_stage(CHAMPION, ...)
#      |
#      |-- challenger is better  -> promote_challenger():  champion becomes archived, challenger becomes champion
#      |
#      `-- challenger is not better -> reject_challenger(): the challenger tag is removed, the champion stays
#
#   FIRST TIME: there is no champion yet, so get_run_by_stage(CHAMPION, ...) raises an error.
#   Start the system by hand: add the tag stage=champion to your best run in the MLflow web page,
#   or run  set_stage(<run_id>, CHAMPION)  once.
#
# WHAT EACH FUNCTION IS FOR
#   log_run_info             save run id + name to a local json file (called by the pipeline after each run)
#   find_runs_by_stage       all runs with a given stage tag
#   get_run_by_stage         the ONE run with a given stage tag (error if there is not exactly one)
#   get_metrics_from_stage   the metrics of that one run
#   set_stage / clear_stage  put or remove the stage tag on a run
#   demote_stale_challengers pre-flight clean-up before a new experiment
#   promote_challenger       the swap: champion -> archived, challenger -> champion
#   reject_challenger        drop the challenger, keep the champion
#   get_metrics_from_runs    metrics of all runs with an older "phase" tag (a different tag, used for grouped experiments)
#   get_run_info             the metrics of one run by its id (the name says "info", but it returns only metrics)
#
# IMPORTANT: THE TRACKING SERVER MUST BE SET FIRST
#   These functions use whatever MLflow server is set in the current Python session. The pipeline does that
#   with dagshub.init(...) and mlflow.set_tracking_uri(...) before it calls them. If you import and call them
#   without setting the server, MLflow silently uses a local ./mlruns folder, finds no runs, and the
#   "expected exactly 1 run" errors appear. The __main__ block at the end shows the setup.
# =====================================================================

# mlflow = the experiment tracking library
import mlflow
# json reads and writes the historical_runs.json file
import json
# Path gives a clean, cross-platform way to work with files and folders
from pathlib import Path
# dagshub = connects MLflow to your DagsHub repository (used only in the __main__ block)
import dagshub
# MlflowClient = the lower-level client, used here to set and delete tags on a run
from mlflow import MlflowClient
# MlflowException = the error MLflow raises when a request fails
from mlflow.exceptions import MlflowException


# set paths for the json file
# __file__ = this file's path. .parent = go up one folder. Two .parent in a row means two folders up.
# With the file at <root>/src/utils/mlflow_utils.py, two parents up is <root>/src, NOT the project root
# (the other scripts use three parents to reach the root). So historical_runs.json is written to src/.
# If you want it in the project root, use three .parent. (If your file is at <root>/utils/mlflow_utils.py, two is right.)
ROOT_DIR = Path(__file__).parent.parent
JSON_FILE_PATH = ROOT_DIR / "historical_runs.json"


# champion / challenger promotion tag scheme.
# One tag key `stage`; a run is either the reigning best (champion), the
# candidate under evaluation (challenger), or a dethroned former champion
# (archived). Invariants: exactly one champion, at most one challenger.
# The names live in constants, so a typo in a string cannot create a new stage by accident.
STAGE_TAG = "stage"
CHAMPION = "champion"
CHALLENGER = "challenger"
ARCHIVED = "archived"


# =====================================================================
# THE LOCAL RUN HISTORY
# =====================================================================

# Appends {"run_id", "run_name"} to historical_runs.json (a list). The file is created if it does not exist.
# run_id   -> MLflow's id of the run
# run_name -> the run's name
# The pipeline calls it after every finished run, so the json is a simple list of the runs in time order.
# (MLflow itself already keeps every run. This file is a quick local list, for example to find the latest run.)
# NOTES: if two experiments run at the same time, one can overwrite the other's line (it reads the whole
# file and writes it back). If the file is empty or damaged, json.load fails.
# Extra argument you can add: encoding="utf-8" in both open(...) calls.
def log_run_info(run_id: str, run_name: str):
    if JSON_FILE_PATH.exists():
        with open(JSON_FILE_PATH, "r") as file:
            historical_runs = json.load(file)
            
    else:
        historical_runs = []
        
    run_dict = {"run_id": run_id,
                "run_name": run_name}
    
    historical_runs.append(run_dict)
    
    # indent=4 -> writes the json in a readable layout, with 4 spaces per level
    with open(JSON_FILE_PATH, "w") as file:
        json.dump(historical_runs, file,indent=4)
        
        
# =====================================================================
# SEARCHING RUNS
# =====================================================================

# Returns the metrics dict of EVERY run that has the tag  phase = tag_name  in the experiment.
# (The "phase" tag is a different, older tag than "stage". The pipeline has a switched-off line
#  mlflow.set_tag("phase", "noise_threshold") that would set it. It groups the runs of one study.)
# tag_name      -> the value of the "phase" tag to look for
# experiment_id -> the id of the experiment to search in (the pipeline gets it with
#                  mlflow.get_experiment_by_name("rag-app").experiment_id)
# search_runs arguments:
#   experiment_ids -> a list of experiment ids to look in
#   filter_string  -> the search rule. Examples: "tags.stage = 'champion'", "metrics.faithfulness > 0.8",
#                     "params.k = '3'" (params are always text, so use quotes), "attributes.status = 'FINISHED'".
#                     Join rules with AND. Text values go in single quotes.
#   output_format  -> "list" returns a list of Run objects (used here). The default "pandas" returns a table.
# Extra arguments you can add: max_results=100 (limit the number), order_by=["metrics.recall DESC"] (sort).
# Each run's run.data.metrics is a dict {metric name: its last logged value}.
def get_metrics_from_runs(tag_name: str, experiment_id: str): 
    searched_runs = mlflow.search_runs(experiment_ids=[experiment_id],
                       filter_string=f"tags.phase = '{tag_name}'",
                       output_format="list")
    
    all_metrics = []
    
    for run in searched_runs:
        metrics_dict = run.data.metrics
        all_metrics.append(metrics_dict)
        
    return all_metrics


# Returns the metrics dict of the single run that has stage = stage_name.
# Use it to compare the challenger and the champion:
#   challenger_metrics = get_metrics_from_stage(CHALLENGER, experiment_id)
#   champion_metrics = get_metrics_from_stage(CHAMPION, experiment_id)
# It raises an error if there is not exactly one such run (see get_run_by_stage).
def get_metrics_from_stage(stage_name: str, experiment_id: str):
    return get_run_by_stage(stage_name, experiment_id).data.metrics


# Returns the metrics dict of one run, found by its id.
# NOTE: the name says "info", but only the METRICS are returned. The full run object has more:
#   run = mlflow.get_run(run_id); run.info (name, status, times), run.data.params, run.data.tags, run.data.metrics.
def get_run_info(run_id: str):
    run = mlflow.get_run(run_id)
    run_metrics = run.data.metrics

    return run_metrics


# =====================================================================
# FINDING RUNS BY STAGE
# =====================================================================

def find_runs_by_stage(stage_name: str, experiment_id: str) -> list:
    """Every run in the experiment currently carrying `stage=<stage_name>`."""
    # Returns a list of Run objects (possibly empty). Deleted runs are not included.
    return mlflow.search_runs(experiment_ids=[experiment_id],
                              filter_string=f"tags.{STAGE_TAG} = '{stage_name}'",
                              output_format="list")


def get_run_by_stage(stage_name: str, experiment_id: str):
    """The single run tagged `stage=<stage_name>`; raises unless exactly one exists."""
    runs = find_runs_by_stage(stage_name, experiment_id)
    # The scheme says there is exactly one champion and at most one challenger.
    # This check makes a broken situation (zero runs or more than one) stop loudly instead of picking a run by guess.
    # !r in the message prints the value with quotes, for example 'champion'.
    if len(runs) != 1:
        raise RuntimeError(
            f"Expected exactly 1 run tagged {STAGE_TAG}={stage_name!r}, found {len(runs)}. "
            f"Fix the tags in the MLflow UI (bootstrap the champion, or clear stray challengers)."
        )
    return runs[0]


# =====================================================================
# CHANGING THE STAGE TAG
# =====================================================================

def set_stage(run_id: str, stage_name: str) -> None:
    """Overwrite the `stage` tag on an arbitrary run."""
    # MlflowClient().set_tag(run_id, key, value) -> sets or replaces one tag on a run.
    # It changes the run on the MLflow server right away. The new MlflowClient() uses the server set in this session.
    MlflowClient().set_tag(run_id, STAGE_TAG, stage_name)


def clear_stage(run_id: str) -> None:
    """Remove the `stage` tag from a run; a missing tag is not an error."""
    try:
        # delete_tag(run_id, key) -> removes the tag
        MlflowClient().delete_tag(run_id, STAGE_TAG)
    except MlflowException:
        pass
# NOTE: `except MlflowException: pass` hides EVERY MLflow error, not only "the tag does not exist".
# A network problem or a login problem would also be ignored, the tag would stay, and the caller would think it was cleared.
# A narrower version ignores only the "not found" case:
#     except MlflowException as error:
#         if error.error_code != "RESOURCE_DOES_NOT_EXIST":
#             raise


# =====================================================================
# THE CHAMPION / CHALLENGER MOVES
# =====================================================================

def demote_stale_challengers(experiment_id: str) -> int:
    """Pre-flight: clear the `stage` tag off any leftover challenger run. Returns count cleared."""
    # Called by execute_experiment_pipeline.py BEFORE a new run starts, so the "at most one challenger" rule holds.
    # Leftovers exist when an earlier cycle ended without a decision (the gate failed or was skipped).
    # The number returned is how many runs were FOUND with the challenger tag (and cleared).
    stale = find_runs_by_stage(CHALLENGER, experiment_id)
    for run in stale:
        clear_stage(run.info.run_id)
    return len(stale)


def promote_challenger(experiment_id: str) -> tuple[str, str]:
    """Swap: reigning champion -> archived, challenger -> champion. Returns (old_id, new_id)."""
    # Both runs must exist exactly once, or get_run_by_stage raises an error and nothing is changed.
    champion = get_run_by_stage(CHAMPION, experiment_id)
    challenger = get_run_by_stage(CHALLENGER, experiment_id)

    # The swap is two separate requests, not one atomic step. If the second one fails, there is no champion.
    # The next call then raises the "expected exactly 1 run" error, and you fix it in the MLflow web page.
    set_stage(champion.info.run_id, ARCHIVED)
    set_stage(challenger.info.run_id, CHAMPION)

    # Safety check after the swap: there must be exactly one champion now.
    remaining = find_runs_by_stage(CHAMPION, experiment_id)
    if len(remaining) != 1:
        raise RuntimeError(
            f"Post-promotion invariant broken: {len(remaining)} runs tagged {STAGE_TAG}={CHAMPION!r}. "
            f"Inspect the MLflow UI immediately."
        )
    return champion.info.run_id, challenger.info.run_id


def reject_challenger(experiment_id: str) -> str:
    """Clear the `stage` tag off the current challenger; champion untouched. Returns the run id."""
    challenger = get_run_by_stage(CHALLENGER, experiment_id)
    clear_stage(challenger.info.run_id)
    return challenger.info.run_id
# NOTE: a rejected run ends with NO stage tag, so you cannot tell later that it was tested and rejected.
# If you want that history, add REJECTED = "rejected" next to the other constants and use
# set_stage(challenger.info.run_id, REJECTED) here instead of clear_stage(...).



if __name__ == "__main__":
    
    # initialize dagshub and mlflow
    # dagshub.init(...) connects to a DagsHub repository and sets MLflow up for it (login on first use).
    # NOTE: 'himanshu1703' / 'llmops-rag-app' must be your own DagsHub account and repository (or one you can write to).
    dagshub.init(repo_owner='himanshu1703', repo_name='llmops-rag-app', mlflow=True)
    

    # set the tracking server
    # The server address. dagshub.init(mlflow=True) already sets it, so this repeats it.
    mlflow.set_tracking_uri("https://dagshub.com/himanshu1703/llmops-rag-app.mlflow")
    
    # fetch the experiment id
    # get_experiment_by_name(name) -> the experiment object (None if the name does not exist); .experiment_id is its id.
    experiment_id = mlflow.get_experiment_by_name("rag-app").experiment_id

# The block above only sets things up and prints nothing. It is a starting point for working by hand.
# After it, you can try (inside this block, or in a Python session after the same setup):
#   print(find_runs_by_stage(CHAMPION, experiment_id))                   # which runs are champions
#   print(get_metrics_from_stage(CHALLENGER, experiment_id))             # the challenger's scores
#   set_stage("<run id>", CHAMPION)                                      # start the system: choose the first champion
#   promote_challenger(experiment_id)  or  reject_challenger(experiment_id)