"""Reject the current challenger run.

Run this when a gate test fails:

    uv run python src/experiment/reject_challenger.py

The challenger's `stage` tag is deleted (the run and its metrics stay in MLflow,
just unlabelled). The champion is left untouched.
"""
import dagshub
import mlflow

from utils.mlflow_utils import CHALLENGER, get_run_by_stage, reject_challenger

dagshub.init(repo_owner='yasin0205', repo_name='LLMOps_Chatbot', mlflow=True)
    
    
    # set the tracking server
    # The server address, as in experiment_tracking_basics.py. Here it is the MLflow server of the DagsHub repo.
    # dagshub.init(mlflow=True) already sets this, so this line repeats it. If the two ever differ, this one wins.
mlflow.set_tracking_uri("https://dagshub.com/yasin0205/LLMOps_Chatbot.mlflow")
    
    # set the experiment name
    # All runs of this script go into the experiment "rag-app". It is created if it does not exist yet.
mlflow.set_experiment("rag-app")

challenger = get_run_by_stage(CHALLENGER, experiment_id)
print(f"challenger : {challenger.info.run_id}  ({challenger.info.run_name})")

reject_challenger(experiment_id)
print(f"cleared stage tag from {challenger.info.run_id}")
