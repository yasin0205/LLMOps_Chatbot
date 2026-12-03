"""Promote the current challenger run to champion.

Run this after both gate tests pass:

    uv run python src/experiment/promote_challenger.py

The reigning champion is retagged `stage=archived`; the challenger is retagged
`stage=champion`. Requires exactly one run tagged `stage=champion` and exactly one
tagged `stage=challenger` (bootstrap the champion by hand in the MLflow UI first).
"""

# =====================================================================
# WHAT THIS SCRIPT DOES
# It is the last step of the CI pipeline (the "promote" job in ci.yaml). It makes the new run the official best run:
#     the old champion -> stage = archived
#     the challenger   -> stage = champion
# Nothing is deleted. Only the stage tags in MLflow (on DagsHub) change. This is the champion / challenger scheme from mlflow_utils.py.
#
# FLOW
#
#   (CI) both gates passed (tests/test_regression.py and tests/test_promotion.py)
#      |
#      v
#   dagshub.init(...) + mlflow.set_tracking_uri(...)      connect to the MLflow server on DagsHub
#      |
#      v
#   get_experiment_by_name("rag-app")                     find the experiment id
#      |
#      v
#   get_run_by_stage(CHAMPION) and get_run_by_stage(CHALLENGER)
#      |     each raises an error unless there is EXACTLY ONE run with that tag
#      |     they are only used here to print which runs are involved
#      v
#   promote_challenger(experiment_id)                     (mlflow_utils.py)
#      |     1. old champion gets stage = archived
#      |     2. challenger gets stage = champion
#      |     3. checks that there is exactly one champion now
#      v
#   print the old and the new champion ids   (in CI, ci.yaml also copies this output to the job summary)
#
# WHEN IT CAN FAIL
#   - no champion yet (the very first time): bootstrap it by hand. In the MLflow web page, add the tag stage = champion to your best run.
#   - no challenger: the experiment job did not tag a run, or the reject script already removed the tag.
#   - more than one run with the same tag: remove the extra tags in the MLflow web page.
#   - no connection, or the token cannot write to this DagsHub repository.
#   Each of these stops the script with an error message that says what was found.
#
# THINGS TO KNOW
#   - Running it again does NOT work after a successful promotion: there is no challenger any more, so the first lookup fails.
#   - The swap is two separate tag changes, not one atomic step. If the second one fails, you end up with NO champion and one challenger.
#     Running the script again cannot repair this (it needs a champion to exist). Repair it by hand: in the MLflow web page, give the challenger
#     the tag stage = champion (or run set_stage(<run id>, CHAMPION) from mlflow_utils.py).
#   - There is no `if __name__ == "__main__":` guard. Everything runs the moment the file is imported or started. Nothing imports it today.
#     Keep it that way, or add the guard, because an accidental import would promote a run.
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
#   CHAMPION, CHALLENGER     -> the stage names "champion" and "challenger"
#   get_run_by_stage         -> the ONE run with a given stage tag (raises an error unless there is exactly one)
#   promote_challenger       -> does the swap: champion -> archived, challenger -> champion
from utils.mlflow_utils import (
    CHAMPION,
    CHALLENGER,
    get_run_by_stage,
    promote_challenger,
)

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

# the two runs that take part. Each call raises an error unless exactly one run has that tag.
champion = get_run_by_stage(CHAMPION, experiment_id)
challenger = get_run_by_stage(CHALLENGER, experiment_id)

# run.info.run_id is MLflow's id of the run; run.info.run_name is its name
print(f"current champion : {champion.info.run_id}  ({champion.info.run_name})")
print(f"challenger       : {challenger.info.run_id}  ({challenger.info.run_name})")

# the swap. It returns (the id of the old champion, the id of the new champion).
old_id, new_id = promote_challenger(experiment_id)
print(f"archived  {old_id}")
print(f"promoted  {new_id} -> {CHAMPION}")