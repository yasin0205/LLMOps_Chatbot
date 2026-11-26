# =====================================================================
# WHAT THIS SCRIPT DOES
# It runs ONE complete experiment, start to finish, and records everything in MLflow (hosted on DagsHub):
#   1. logs the settings of the experiment (from params.yaml)
#   2. runs the RAG app on every golden question and saves the test cases   (generate_eval_dataset.py)
#   3. scores the test cases with the 7 metrics                             (evaluate_rag_app.py)
#   4. logs the scores, the reports, the system prompt, the datasets and the code
#   5. tags the run "challenger", so later steps can compare it with the current best run
# It is the script that ties together all the other scripts of the project.
#
# HOW YOU USE IT
#   change a setting in params.yaml (chunk_size, llm, k, prompt label, ...)
#   -> run this script (it costs money: every golden goes through the app and 7 metrics)
#   -> open the DagsHub MLflow page and compare the new run with the earlier ones.
#   The golden dataset is NOT regenerated here. It stays the same between experiments, so scores
#   from different runs can be compared fairly (generate_goldens.py is run separately, only when needed).
#
# FLOW OF THE WHOLE SYSTEM
#
#   .env  --load_dotenv()-->  OpenAI, Langfuse and DagsHub credentials
#      |
#      v
#   dagshub.init(...)  +  mlflow.set_tracking_uri(...)  +  mlflow.set_experiment("rag-app")
#      |                 connect to the MLflow server on DagsHub and pick the experiment
#      v
#   PRE-FLIGHT   demote_stale_challengers(...)   remove the "challenger" tag from leftover runs of earlier cycles,
#      |                                          so only this new run will be the challenger
#      v
#   with mlflow.start_run():                      ----- everything below belongs to ONE run -----
#      |
#      |  1. params      params_config.model_dump() -> flatten_params() -> mlflow.log_params()
#      |  2. test cases  generate_evaluation_dataset()   RAG app answers every golden question
#      |  3. scores      evaluate_app()                  7 metrics -> results .json + report .md in <root>/reports/
#      |  4. artifacts   get_latest_results() finds the newest results and report files -> log_artifact()
#      |  5. metrics     get_metrics_from_results(): average score per metric -> mlflow.log_metrics()
#      |  6. prompt      import_system_prompt(label) from Langfuse -> mlflow.log_text()
#      |  7. datasets    get_artifact_name() -> log_artifact() for the eval dataset and the golden dataset
#      |  8. code        return_code_files() -> log_artifact() for each code file
#      |  9. tag         mlflow.set_tag("stage", "challenger")   (last, so only finished runs get the tag)
#      v
#   after the run:  log_run_info(run_id, run_name)   saves the run id and name to a json file
#                   (for the later regression / promotion steps)
#
# WHERE THIS FITS IN THE PROJECT
#   params.yaml (config) -> rag_workflow.py (app) -> generate_eval_dataset.py -> evaluate_rag_app.py
#   -> MLflow logging (this file) -> comparing challenger and champion runs (regression / promotion gates).
#   Files I have not seen: utils/mlflow_utils.py (log_run_info, demote_stale_challengers), app/clients.py,
#   app/vector_store.py, and the promotion scripts. Their behaviour below is taken from the comments in this file.
#
# THINGS TO CHECK BEFORE TRUSTING A RUN
#   A. The saved-embeddings folder is built once and then reused. If you change chunk_size, chunk_overlap,
#      the embedding model or its dimensions in params.yaml, the app may still use the OLD vector store,
#      while MLflow records the NEW settings. Then the logged settings and the real behaviour disagree.
#      Delete the store (or give it a new collection / folder name) before such an experiment.
#   B. The DagsHub repo below (himanshu1703/llmops-rag-app) must be YOUR repo, or one you can write to.
#      Otherwise change repo_owner, repo_name and the tracking URI.
#   C. If the evaluation fails halfway, the run is marked FAILED and no challenger tag is set.
# =====================================================================

# generate_evaluation_dataset = runs the RAG app on every golden and saves the test cases (generate_eval_dataset.py)
from data.generate_eval_dataset import generate_evaluation_dataset
# evaluate_app = runs the 7 metrics on the saved test cases and writes the results and the report (evaluate_rag_app.py)
from evals.application_evals.evaluate_rag_app import evaluate_app
# Path gives a clean, cross-platform way to work with files and folders
from pathlib import Path
# your own config object, built from params.yaml and checked by config_types.py
from config.parameter_config import params_config
# load_dotenv reads the .env file (the API keys live there)
from dotenv import load_dotenv
# get_client = the Langfuse client (used to read the system prompt)
from langfuse import get_client
# Literal = a type hint meaning "exactly one of these values" (used on get_artifact_name)
from typing import Literal
# json reads the results file
import json
# mlflow = the experiment tracking library
import mlflow
# logging pieces: used to print progress messages
import logging
from logging import INFO
# dagshub = connects MLflow to your DagsHub repository (the hosted MLflow server)
import dagshub
# (json is imported a second time here. It is harmless; one of the two lines can be removed.)
import json
# helper functions from your own utils file:
#   log_run_info             -> saves the run id and name to a json file
#   demote_stale_challengers -> removes the "challenger" tag from old runs
from utils.mlflow_utils import log_run_info, demote_stale_challengers

# load the api keys
load_dotenv()

# __file__ = this script's path. .parent = go up one folder. Three .parent in a row means three folders up.
# With the file at <root>/src/<folder>/execute_experiment_pipeline.py, three parents up is <root>.
# (The other scripts use .resolve() first, which makes the path absolute; adding it here is safer.)
ROOT_DIR = Path(__file__).parent.parent.parent


# =====================================================================
# HELPER 1: FLATTEN THE SETTINGS
# =====================================================================

# MLflow params are a flat list of name/value pairs, but params_config is nested (sections inside sections).
# This function turns the nested dict into a flat one.
#   {"rag_app": {"k": 3}, "evaluation": {"async_config": {"max_concurrent": 5}}}
#   becomes {"k": 3, "max_concurrent": 5}
# It calls itself for every inner dict (recursion).
def flatten_params(params_dict: dict) -> dict:
    config_dict = {}
    
    for key, value in params_dict.items():
        if isinstance(value, dict):
            config_dict.update(flatten_params(value))
        else:
            if key in config_dict:
                raise ValueError(f"Duplicate key found: {key}")
            config_dict[key] = value
    
    return config_dict
# NOTES:
#   - The section names are dropped, so two settings with the same name in different sections would clash.
#     The check above only catches a clash with a setting of the same level. A clash between two nested sections
#     is overwritten silently by update(). Today params.yaml has no repeated names, so it works.
#   - A safer version keeps the section name in the key. It is a bit longer, but names like "rag_app.chunk_size" cannot clash:
#         def flatten_params(params_dict: dict, prefix: str = "") -> dict:
#             config_dict = {}
#             for key, value in params_dict.items():
#                 name = f"{prefix}{key}"
#                 if isinstance(value, dict):
#                     config_dict.update(flatten_params(value, prefix=f"{name}."))
#                 else:
#                     config_dict[name] = value
#             return config_dict
#     (It would rename the params of new runs, so they would no longer line up with old runs in the comparison table.)


# =====================================================================
# HELPER 2: FIND THE NEWEST RESULTS AND REPORT FILES
# =====================================================================

# Returns the NAME (without the extension) of the "latest" file in a folder.
# dir_path -> the folder to look in (a Path or a string)
# pattern  -> which files to look at, for example "*.json" or "*.md"
def get_latest_results(dir_path: Path | str, pattern: str):
    if isinstance(dir_path, str):
        dir_path = Path(dir_path)
    
    if not dir_path.is_dir():
        raise ValueError("Provided path is not a directory")

    filenames = []
    
    files = dir_path.glob(pattern)
    for file in files:
        filenames.append(file.stem)
        
    return max(filenames)
# NOTES:
#   - max() on the file names picks the last one in alphabetical order. That is the newest file ONLY if the names
#     start with a date and time (DeepEval's result files do). It does not look at the real file time.
#   - If the folder has no matching file, max() fails with "max() arg is an empty sequence".
#   - If this run did not write a new file but an old one exists, the OLD file is picked and logged as if it were new.
#     A safer check is the modification time:
#         files = list(dir_path.glob(pattern))
#         newest = max(files, key=lambda f: f.stat().st_mtime)
#         return newest.stem


# =====================================================================
# HELPER 3: READ THE AVERAGE SCORE OF EACH METRIC
# =====================================================================

# Reads the DeepEval results json and returns {metric name: average score over all test cases}.
# results_json_path -> the results file written by evaluate_app()
def get_metrics_from_results(results_json_path: Path | str) -> dict:
    metrics = {}
    
    # json.load turns the file into Python dicts and lists. "metricsScores" is the list with one entry per metric.
    with open(results_json_path, "r") as file:
        metrics_results = json.load(file)["metricsScores"]
        
    for result in metrics_results:
        # DeepEval names a G-Eval metric like "answer correctness [GEval]". removesuffix cuts off "[GEval]".
        # Other metrics (for example "Faithfulness") are just stripped of spaces.
        metric_name = result["metric"].removesuffix("[GEval]") if "[GEval]" in result["metric"] else result["metric"].strip()
        # "scores" = the list of scores of this metric, one per test case (each between 0 and 1)
        scores = result["scores"]
        # average, rounded to 2 decimals
        avg_scores = round((sum(scores) / len(scores)), 2)
        
        metrics[metric_name] = avg_scores
    
    return metrics
# NOTES:
#   - removesuffix("[GEval]") leaves the space before it, so the name would be "answer correctness " with a space
#     at the end. If your results show that, use  result["metric"].removesuffix("[GEval]").strip()  for both cases.
#     Check what your thresholds file expects before you change the names.
#   - If a metric has no scores at all (for example it failed on every test case), len(scores) is 0 and the
#     division fails with ZeroDivisionError.
#   - The names come from DeepEval: "Contextual Recall", "Contextual Precision", "Contextual Relevancy",
#     "Answer Relevancy", "Faithfulness", "answer correctness", "simple explanation" (with spaces and capitals).
#     That is different from the underscore names used in experiment_tracking_basics.py.



# =====================================================================
# HELPER 4: GET THE SYSTEM PROMPT FROM LANGFUSE
# =====================================================================

# Returns the TEXT of the system prompt (see load_system_prompt.py for all the get_prompt options).
# label -> which Langfuse label to load: "production", "staging" or "latest". Default "staging".
#          In the main block it is called with params_config.rag_app.prompt_label (production in params.yaml),
#          so a version with that label must exist, or get_prompt raises an error.
def import_system_prompt(label: str="staging") -> str:
    langfuse = get_client()
    sys_prompt = langfuse.get_prompt(
        name="rag_app_system_prompt",
        type="text",
        label=label
    )
    
    return sys_prompt.prompt
# NOTE: only the text is returned. The version number (sys_prompt.version) would tell you exactly which
# version was used, and it is not saved in MLflow. You could return it too and log it with mlflow.log_param("prompt_version", ...).



# =====================================================================
# HELPER 5: PATHS OF THE DATASET FILES
# =====================================================================

# Returns (the path of the dataset file, the folder name to save it under inside the MLflow run).
# artifact_type     -> "eval_dataset" (the test cases) or "golden_dataset" (the goldens). Any other value returns None.
# save_artifact_dir -> the sub-folder name inside the MLflow run's artifacts
# The file names come from params.yaml (evaluation_dataset_filename, golden_dataset_filename).
# NOTE: the type hint says tuple[str, str], but the first item is a Path, not a str. It works the same.
def get_artifact_name(artifact_type: Literal["eval_dataset", "golden_dataset"], save_artifact_dir: str) -> tuple[str, str]:
    DATA_PATH = ROOT_DIR / "data" / "evaluation"
    
    if artifact_type == "eval_dataset":
        artifact_path = (DATA_PATH / "eval_dataset" /  params_config.evaluation_dataset.evaluation_dataset_filename).with_suffix(".json")
        return (artifact_path, save_artifact_dir)
    
    elif artifact_type == "golden_dataset":
        artifact_path = (DATA_PATH / "goldens" /  params_config.golden_dataset.golden_dataset_filename).with_suffix(".json")
        return (artifact_path, save_artifact_dir)
    
    
# =====================================================================
# HELPER 6: THE CODE FILES TO SAVE WITH THE RUN
# =====================================================================

# Returns the list of code files (as strings) that are saved with every run, so you can see later
# exactly which code produced the scores.
# NOTE: log_artifact fails if one of these files does not exist. That would happen at the END of the run, after the
# expensive evaluation, so check that all six files exist first.
# Not in the list: params.yaml, parameter_config.py, config_types.py, utils/mlflow_utils.py and this script.
# params.yaml is worth adding, as an exact copy of the settings:  mlflow.log_artifact(ROOT_DIR / "params.yaml", "config")
def return_code_files():
    CODE_PATHS = ROOT_DIR / "src"
    
    app_code_path = CODE_PATHS / "app" /"rag_workflow.py"
    #clients_code_path = CODE_PATHS / "app" / "clients.py"
    #vector_store_code_path = CODE_PATHS / "app" / "vector_store.py"
    eval_data_path = CODE_PATHS / "data" / "generate_eval_dataset.py"
    evaluation_path = CODE_PATHS / "evals" / "application_evals" / "evaluate_rag_app.py"
    golden_dataset_path = CODE_PATHS / "data" / "generate_goldens.py"

    code_files = [app_code_path, eval_data_path, evaluation_path, golden_dataset_path]
    
    return [file.as_posix() for file in code_files]


# =====================================================================
# THE MAIN BLOCK: THE EXPERIMENT
# =====================================================================

# This block runs only when you start this file directly (python execute_experiment_pipeline.py),
# not when another file imports it.
if __name__ == "__main__":

    # ---- STEP 1: CONNECT TO MLFLOW ON DAGSHUB ----

    # initialize dagshub and mlflow
    # dagshub.init(repo_owner, repo_name, mlflow=True) -> connects to a DagsHub repository and sets MLflow up for it
    #   (it also sets the tracking address and the login). The first time, it asks you to log in
    #   (a browser window opens), or it can use a DagsHub token from your environment (DAGSHUB_USER_TOKEN).
    # NOTE: 'himanshu1703' / 'llmops-rag-app' must be your own DagsHub account and repository (or one you can write to).
    dagshub.init(repo_owner='yasin0205', repo_name='LLMOps_Chatbot', mlflow=True)
    
    
    # set the tracking server
    # The server address, as in experiment_tracking_basics.py. Here it is the MLflow server of the DagsHub repo.
    # dagshub.init(mlflow=True) already sets this, so this line repeats it. If the two ever differ, this one wins.
    mlflow.set_tracking_uri("https://dagshub.com/yasin0205/LLMOps_Chatbot.mlflow")
    
    # set the experiment name
    # All runs of this script go into the experiment "rag-app". It is created if it does not exist yet.
    mlflow.set_experiment("rag-app")
    
    # do the logging
    # A logger prints progress messages with the time. (For the details of getLogger, StreamHandler, Formatter
    # and the levels, see generate_eval_dataset.py.)
    logger = logging.getLogger(name="MLflow logger")
    # add stream handler
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    logger.setLevel(INFO)
    # add formatter
    formatter = logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    handler.setFormatter(fmt=formatter)

    # ---- STEP 2: PRE-FLIGHT CLEAN-UP ----

    # pre-flight: this run becomes the new challenger, so clear the stage tag
    # off any leftover challenger from a prior (failed or superseded) cycle.
    # get_experiment_by_name(name) -> the experiment object; .experiment_id is its id.
    experiment_id = mlflow.get_experiment_by_name("rag-app").experiment_id
    # demote_stale_challengers(experiment_id) -> from utils/mlflow_utils.py. From the comment above:
    # it removes the "challenger" tag from old runs and returns how many it changed.
    demoted = demote_stale_challengers(experiment_id)
    logger.info(f"Pre-flight: demoted {demoted} stale challenger run(s)")

    # ---- STEP 3: THE RUN ----

    # start_run() without arguments -> MLflow gives the run a random name (for example "bright-fox-123").
    # Add run_name="chunk270_k3" to choose your own (see experiment_tracking_basics.py for the other arguments).
    with mlflow.start_run() as run:
    
        # -- 3.1 the settings --
        # get all the params
        # model_dump() turns the checked config object into a plain nested dict
        all_params = params_config.model_dump()
        params_dict = flatten_params(all_params)
        
        # log params on mlflow
        # log_params({...}) saves all the settings at once. They are fixed for this run.
        mlflow.log_params(params_dict)
        logger.info("Parameters Logged")
        
        # -- 3.2 the test cases --
        # generate evaluation data
        # Runs the RAG app on every golden question and saves the test cases (question, expected answer,
        # actual answer, retrieved chunks). This is the part that calls the app's LLM for every golden.
        generate_evaluation_dataset()
        logger.info("evaluation dataset created")
        
        # -- 3.3 the scores --
        #run the eval pipeline
        # Runs the 7 metrics on all test cases with the judge LLM, and writes a results .json
        # and a report .md into <root>/reports/.
        evaluate_app()
        logger.info("evaluation complete")
        
        # -- 3.4 the results and report files --
        # paths for latest reports
        # NOTE: these folder names are typed here. They match display_config in params.yaml
        # (results_dir: evaluation_results, report_dir: evaluation_report). If you change those two settings,
        # change these two lines too, or read the names from params_config.evaluation.display_config.
        RESULT_DIR = ROOT_DIR / "reports" / "evaluation_results"
        REPORT_DIR = ROOT_DIR / "reports" / "evaluation_report"
        
        # get the latest files after eval pipeline
        latest_results_filename = get_latest_results(RESULT_DIR, "*.json")
        latest_report_filename = get_latest_results(REPORT_DIR, "*.md")

        # rebuild the full paths (as strings) from the names
        results_file = (RESULT_DIR / latest_results_filename).with_suffix(".json").as_posix()
        report_file = (REPORT_DIR / latest_report_filename).with_suffix(".md").as_posix()
        
        # log the evaluation results
        # log_artifact(file, folder) -> copies the file into the run, inside the sub-folder "results" / "reports"
        mlflow.log_artifact(results_file, "results")
        mlflow.log_artifact(report_file, "reports")
        logger.info("Results and Report logged")
        
        # -- 3.5 the metrics --
        # log the metrics
        # Reads the average score of each metric from the results file and saves them as MLflow metrics.
        # (This is the real version of the hand-typed numbers in experiment_tracking_basics.py.)
        metrics = get_metrics_from_results(results_file)
        mlflow.log_metrics(metrics)
        logger.info("Metrics Logged")
        
        # -- 3.6 the system prompt --
        # log the system prompt
        # Gets the prompt text from Langfuse (label from params.yaml: rag_app.prompt_label) and saves it as a text file.
        # log_text(text, artifact_file) -> saves a string as a file inside the run.
        system_prompt = import_system_prompt(params_config.rag_app.prompt_label)
        mlflow.log_text(system_prompt,
                        artifact_file="system_prompt.txt")
        logger.info("System prompt logged")
        
        
        # -- 3.7 the datasets --
        # log the datasets
        # get_artifact_name returns (file path, folder name inside the run). [0] is the path, [1] is the folder.
        eval_dataset_artifact = get_artifact_name(artifact_type="eval_dataset",
                                            save_artifact_dir="eval_dataset")
        golden_dataset_artifact = get_artifact_name(artifact_type="golden_dataset",
                                                save_artifact_dir="golden_dataset")
        mlflow.log_artifact(eval_dataset_artifact[0], eval_dataset_artifact[1])
        mlflow.log_artifact(golden_dataset_artifact[0], golden_dataset_artifact[1])
        logger.info("logged evaluation and golden datasets")
        
        # -- 3.8 the code --
        # log the code files
        code_files = return_code_files()
        
        for code_file in code_files:
            mlflow.log_artifact(code_file, "code")
        logger.info("code files logged")
    
        # -- 3.9 the tag --
        # set tag for the run
        # set_tag(key, value) -> a label on the run (unlike params, a tag can be changed later). Tags are used to
        # search and filter runs. The line below was used for an earlier experiment and is switched off:
        # mlflow.set_tag("phase", "noise_threshold")

        # mark this run as the candidate for the regression / promotion gates
        # It is set LAST, so a run that failed earlier never gets the tag.
        mlflow.set_tag("stage", "challenger")
        logger.info("Run tagged stage=challenger")
        
    # ---- STEP 4: AFTER THE RUN ----

    # extract info from run
    # `run` still holds the details after the with-block has closed the run.
    run_id = run.info.run_id
    run_name = run.info.run_name
    
    # log to json file
    # log_run_info (from utils/mlflow_utils.py) saves the run id and name to a json file, so that later steps
    # (the regression / promotion gates) know which run is the latest challenger.
    log_run_info(run_id, run_name)

# Run this file with:  uv run python src/<folder>/execute_experiment_pipeline.py
# (use the real folder path; the imports at the top need src to be on the Python path, as for your other scripts)