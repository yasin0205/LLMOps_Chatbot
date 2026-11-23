# =====================================================================
# WHAT THIS FILE DOES
# It loads params.yaml, CHECKS it, and gives every other script one ready object: params_config.
# The three files work together:
#   params.yaml        -> the values (the settings you edit)
#   config_types.py    -> the rules (which settings must exist and what type each one has)
#   parameter_config.py -> the loader (this file: reads the yaml and checks it against the rules)
#
# WHY HAVE A CONFIG LIKE THIS?
#   Before, the same numbers were typed in many places (rag_workflow.py, the Langfuse scripts, the MLflow
#   script, ...), and they drifted apart. With a config, you change a setting in ONE place, and every
#   script reads it. A typo or a wrong type is caught immediately, with a clear error, instead of
#   causing a strange failure later in the middle of an expensive run.
#
# FLOW OF THE WHOLE SYSTEM
#
#   params.yaml                         the settings, edited by you
#      |  open(...) + yaml.safe_load()  -> a plain Python dict
#      v
#   Params.model_validate(dict, strict=True)      (the rules are in config_types.py)
#      |  checks that every setting exists, that there are no unknown settings,
#      |  and that every value has exactly the right type (no automatic conversion)
#      |  any problem -> a ValidationError that names the exact setting
#      v
#   params_config                       a typed object. Each section is an attribute:
#      |                                params_config.rag_app, .golden_dataset, .evaluation_dataset, .evaluation
#      v
#   the scripts import it:  from config.parameter_config import params_config
#
#   WHO READS WHICH SECTION
#     rag_app             -> rag_workflow.py (planned: the app's models, chunking, retriever settings)
#                            and the Langfuse / MLflow scripts (to log the same settings)
#     golden_dataset      -> generate_goldens.py (and its file name is used by generate_eval_dataset.py)
#     evaluation_dataset  -> generate_eval_dataset.py, evaluate_rag_app.py (the test cases file name)
#     evaluation          -> evaluate_rag_app.py (judge model, parallel settings, report folders)
#
# IMPORTANT: the last line of this file runs at IMPORT time. The first script that imports
# params_config loads and checks the whole yaml. If params.yaml has a mistake, that script stops right
# away with a ValidationError (fail early, which is what you want).
#
# HOW TO ADD A NEW SETTING
#   1. add the key and value to params.yaml, in the right section
#   2. add the field to the matching class in config_types.py (same name, right type)
#   3. use it in a script:  params_config.<section>.<field>
#   If you do only step 1 or only step 2, validation fails (unknown setting, or missing setting).
#
# HOW A SCRIPT CAN USE IT (examples)
#   rag = params_config.rag_app
#   llm = ChatOpenAI(model=rag.llm)
#   embedder = OpenAIEmbeddings(model=rag.embedding_model, dimensions=rag.embedding_dimensions)
#   retriever = vs.as_retriever(search_type=rag.search_type, search_kwargs={"k": rag.k})
#   # log the same settings to Langfuse and MLflow, so all three always agree:
#   langfuse.create_prompt(..., config=rag.model_dump())
#   mlflow.log_params(rag.model_dump())
#   (model_dump() turns a section into a plain dict.)
# =====================================================================

# yaml = reads the params.yaml file (the PyYAML library)
import yaml
# Path gives a clean, cross-platform way to work with files and folders
from pathlib import Path
# Params = the top-level rules class from config_types.py (it holds all four sections)
from config.config_types import Params


# define the paths
# __file__ = this file's path. .resolve() makes it absolute.
# .parent = go up one folder. Three .parent in a row means three folders up.
# With the file at <root>/src/config/parameter_config.py, three parents up is <root>.
# If you move the file to a different depth, ROOT_DIR points to the wrong place.
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
# the yaml file sits in the project root
PARAMS_PATH = ROOT_DIR / "params.yaml"

# load the config file
# params_path -> the path of the yaml file (a Path or a string)
def load_config(params_path: Path | str):
    # open(path, "r") -> read mode. The `with` block closes the file by itself at the end.
    # Extra argument: encoding="utf-8" -> use it if your yaml has non-English characters,
    # because on Windows the default encoding can break them.
    with open(params_path, "r") as file:
        # safe_load -> turns the yaml text into Python dicts, lists, numbers, strings and booleans.
        # "Safe" means it cannot run code hidden in the file (prefer it over yaml.load).
        # An empty file gives None, which then fails the validation below.
        yaml_config = yaml.safe_load(file)
        
        # validate the params
        # model_validate(obj, strict) -> builds a Params object from the dict and checks it against the rules.
        # obj    -> the dict from the yaml
        # strict -> True means NO automatic type conversion. For example the text "3" is rejected for an int
        #           field, and the text "0.6" is rejected for a float field. False would convert them quietly.
        # Rules from config_types.py also apply: every field must be present (no defaults are defined),
        # and no unknown key is allowed (extra="forbid"), so a typo like "chunck_size" is caught.
        # It raises pydantic.ValidationError, and the message names the setting and what is wrong with it.
        # Other ways: Params(**yaml_config) does the same check (strict only if the class says so);
        #             Params.model_validate_json(text) reads json text.
        params_config = Params.model_validate(obj=yaml_config,
                              strict=True)
        return params_config
    
# load once, when this file is imported. Every script that does
#   from config.parameter_config import params_config
# gets this same object. (Python imports a file only once per run.)
params_config = load_config(PARAMS_PATH)