"""Promote the current challenger run to champion.

Run this after both gate tests pass:

    uv run python src/experiment/promote_challenger.py

The reigning champion is retagged `stage=archived`; the challenger is retagged
`stage=champion`. Requires exactly one run tagged `stage=champion` and exactly one
tagged `stage=challenger` (bootstrap the champion by hand in the MLflow UI first).
"""
import dagshub
import mlflow

from utils.mlflow_utils import (
    CHAMPION,
    CHALLENGER,
    get_run_by_stage,
    promote_challenger,
)

# initialize dagshub and mlflow
dagshub.init(repo_owner='yasin0205', repo_name='LLMOps_Chatbot', mlflow=True)
    
    
    # set the tracking server
    # The server address, as in experiment_tracking_basics.py. Here it is the MLflow server of the DagsHub repo.
    # dagshub.init(mlflow=True) already sets this, so this line repeats it. If the two ever differ, this one wins.
mlflow.set_tracking_uri("https://dagshub.com/yasin0205/LLMOps_Chatbot.mlflow")
    
    # set the experiment name
    # All runs of this script go into the experiment "rag-app". It is created if it does not exist yet.
mlflow.set_experiment("rag-app")
champion = get_run_by_stage(CHAMPION, experiment_id)
challenger = get_run_by_stage(CHALLENGER, experiment_id)

print(f"current champion : {champion.info.run_id}  ({champion.info.run_name})")
print(f"challenger       : {challenger.info.run_id}  ({challenger.info.run_name})")

old_id, new_id = promote_challenger(experiment_id)
print(f"archived  {old_id}")
print(f"promoted  {new_id} -> {CHAMPION}")
