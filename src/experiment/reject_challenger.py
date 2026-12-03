"""Reject the current challenger run.

Run this when a gate test fails:

    uv run python src/experiment/reject_challenger.py

The challenger's `stage` tag is deleted (the run and its metrics stay in MLflow,
just unlabelled). The champion is left untouched.
"""

# =====================================================================
# WHAT THIS SCRIPT DOES
# It is the "no" answer of the CI pipeline. When a gate fails (the regression gate or the promotion gate in ci.yaml), this script removes the
# stage = challenger tag from the new run. The champion stays exactly as it was.
# The rejected run is NOT deleted. Its metrics, artifacts and prompt stay in MLflow, so you can still study why it failed. It just has no stage tag.
#
# FLOW
#
#   (CI) a gate step failed
#      |
#      v
#   dagshub.init(...) + mlflow.set_tracking_uri(...)      connect to the MLflow server on DagsHub
#      |
#      v
#   get_experiment_by_name("rag-app")                     find the experiment id
#      |
#      v
#   get_run_by_stage(CHALLENGER)                          the one run with stage = challenger (raises an error unless there is exactly one)
#      |                                                  it is only used here to print which run is rejected
#      v
#   reject_challenger(experiment_id)                      (mlflow_utils.py) deletes the stage tag of that run
#      |
#      v
#   print the id of the run that was cleared
#
# WHY CLEAR THE TAG?
#   The rule is "at most one challenger". If a failed challenger kept its tag, the next experiment run would have to clean it up first
#   (demote_stale_challengers does that as a safety net at the start of the experiment job). Rejecting right away keeps the state clean.
#
# THINGS TO KNOW
#   - It needs a challenger. If there is none (or more than one), the script stops with an error that says what was found. In CI this only
#     happens after a gate failure, when the challenger exists.
#   - The final message "cleared stage tag from ..." is printed even if the tag could not really be removed: clear_stage in mlflow_utils.py ignores
#     every MLflow error (a network problem too). To be sure, add a check at the end:
#         from utils.mlflow_utils import find_runs_by_stage
#         if find_runs_by_stage(CHALLENGER, experiment_id):
#             raise SystemExit("The challenger tag is still there")
#   - A rejected run ends with no stage tag, so later you cannot tell it from a run that was never a challenger. If you want that history,
#     tag it "rejected" instead of clearing it (see the note at reject_challenger in mlflow_utils.py).
#   - ci.yaml runs this after ANY failed gate step, also when the failure was a broken connection or an empty thresholds.json. A good challenger can be
#     rejected that way. ci.yaml shows how to reject only when pytest itself reports failed tests (exit code 1).
#   - There is no `if __name__ == "__main__":` guard. Everything runs the moment the file is imported or started. Nothing imports it today.
#   - Running it by hand changes the SAME shared MLflow data that CI uses. You need DAGSHUB_USER_TOKEN in your environment (or the login that
#     dagshub.init opens in the browser).
#   - The repository name below, himanshu1703/llmops-rag-app, must be a repository your token can write to, and the same one that the other scripts and
#     tests use (tests/test_regression.py currently uses yasin0205/LLMOps_Chatbot).
# =====================================================================

# dagshub = connects MLflow to your DagsHub repository (the hosted MLflow server)
import dagshub
# mlflow = the experiment tracking library
import mlflow

# from mlflow_utils.py:
#   CHALLENGER          -> the stage name "challenger"
#   get_run_by_stage    -> the ONE run with a given stage tag (raises an error unless there is exactly one)
#   reject_challenger   -> finds the challenger and deletes its stage tag
from utils.mlflow_utils import CHALLENGER, get_run_by_stage, reject_challenger

# initialize dagshub and mlflow
# dagshub.init(repo_owner, repo_name, mlflow=True) -> connects to a DagsHub repository and sets MLflow up for it.
#   In CI, it reads the token from the environment variable DAGSHUB_USER_TOKEN. On your own computer, the first time it opens a login in the browser.
dagshub.init(repo_owner='yasin0205', repo_name='LLMOps_Chatbot', mlflow=True)
    
    
    # set the tracking server
    # The server address, as in experiment_tracking_basics.py. Here it is the MLflow server of the DagsHub repo.
    # dagshub.init(mlflow=True) already sets this, so this line repeats it. If the two ever differ, this one wins.
mlflow.set_tracking_uri("https://dagshub.com/yasin0205/LLMOps_Chatbot.mlflow")
    
    # set the experiment name
    # All runs of this script go into the experiment "rag-app". It is created if it does not exist yet.
mlflow.set_experiment("rag-app")

# the run that will be rejected. It raises an error unless exactly one run has the challenger tag.
challenger = get_run_by_stage(CHALLENGER, experiment_id)
# run.info.run_id is MLflow's id of the run; run.info.run_name is its name
print(f"challenger : {challenger.info.run_id}  ({challenger.info.run_name})")

# deletes the stage tag of the challenger. The champion is not touched.
reject_challenger(experiment_id)
print(f"cleared stage tag from {challenger.info.run_id}")