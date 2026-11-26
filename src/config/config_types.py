# =====================================================================
# WHAT THIS FILE DOES
# It defines the RULES for params.yaml: which settings must exist, in which section, and what type
# each value must have. parameter_config.py checks the yaml against these classes.
# The yaml file is the values, this file is the rules, parameter_config.py is the loader.
#
# HOW IT WORKS (pydantic)
#   - Each class is one SECTION (or sub-section) of params.yaml.
#   - Each line like  chunk_size: int  says: "this setting must exist, and must be a whole number".
#   - A class used as a type (for example  filtration_config: FiltrationConfig ) is a NESTED section.
#   - The classes must be written in order: a class has to be defined BEFORE another class uses it.
#     That is why Params is last.
#
# THE STRUCTURE (the same shape as params.yaml)
#
#   Params
#   |-- rag_app: RagAppConfig
#   |-- golden_dataset: GoldenDatasetConfig
#   |       |-- filtration_config: FiltrationConfig
#   |       |-- evolution_config: EvolutionConfig
#   |       `-- context_construction_config: ContextConstructionConfig
#   |-- evaluation_dataset: EvaluationDatasetConfig
#   `-- evaluation: EvaluationConfig
#           |-- async_config: AsyncConfig
#           `-- display_config: DisplayConfig
#
# WHAT THE VALIDATION CATCHES (together with strict=True in parameter_config.py)
#   - a missing setting          -> error "Field required"  (no setting has a default value)
#   - an unknown or misspelled setting -> error "Extra inputs are not permitted"  (because of extra="forbid")
#   - a wrong type, for example the text "3" for an int, or 0.5 for an int -> error (strict mode does not convert)
#   Every error names the exact place, like  golden_dataset -> filtration_config -> filtration_threshold.
#
# WHAT IT DOES NOT CATCH (the type is right, but the value can still be wrong)
#   - a model name with a typo (any text is accepted for a str)
#   - search_type with a wrong word (any text is accepted)
#   - evolutions keys that are misspelled, or probabilities that do not add up to 1
#   - a negative k, or a threshold above 1
#   Options to catch these are at the end of this file.
#
# NAME NOTE: AsyncConfig, DisplayConfig, FiltrationConfig, EvolutionConfig and ContextConstructionConfig
# are ALSO class names in DeepEval (generate_goldens.py and evaluate_rag_app.py import those). They are different
# classes. This file's versions are only used inside Params, and parameter_config.py imports only Params,
# so there is no clash. Do not import both kinds into the same file without renaming one (import ... as ...).
# =====================================================================

# BaseModel = the pydantic base class. A class that inherits from it gets automatic type checking.
from pydantic import BaseModel


# ---------------------------------------------------------------------
# SECTION rag_app: the settings of the RAG app itself (read as params_config.rag_app)
# ---------------------------------------------------------------------
class RagAppConfig(BaseModel):
    
    prompt_label: str            # which Langfuse label to load the system prompt with: "production", "staging" or "latest"
    llm: str                     # the chat model that writes the answers, for example "gpt-5-mini"
    embedding_model: str         # the model that makes vectors: "text-embedding-3-small" or "text-embedding-3-large"
    embedding_dimensions: int    # vector length. Full size: 1536 for 3-small, 3072 for 3-large. Smaller is allowed.
    chunk_size: int              # tokens per chunk when the documents are split
    chunk_overlap: int           # tokens repeated between neighbouring chunks
    tokenizer_encoding: str      # how tokens are counted: "o200k_base" (gpt-4o / gpt-5 family) or "cl100k_base" (older)
    collection_name: str         # the Chroma collection name. A new name = a fresh empty collection.
    search_type: str             # "similarity" | "mmr" | "similarity_score_threshold" (only checked as text here)
    k: int                       # how many chunks the retriever returns
    contextual_compression: bool # True = an LLM trims each retrieved chunk to the part that answers the question.
                                 # It costs one extra LLM call per chunk, and the trimmed text is what the LLM sees.
    compression_llm: str         # the model that does that trimming. Only used when contextual_compression is True,
                                 # but the setting must still exist when it is False (there are no defaults).
    
    # model_config = the settings of the class itself.
    # "extra": "forbid" -> an unknown key in the yaml is an error. This catches typos like "chunck_size".
    # Other choices: "ignore" (unknown keys are dropped silently), "allow" (unknown keys are kept).
    model_config = {"extra": "forbid"}
    

# ---------------------------------------------------------------------
# SECTION golden_dataset.filtration_config: how weak test questions are filtered out
# (feeds DeepEval's FiltrationConfig in generate_goldens.py)
# ---------------------------------------------------------------------
class FiltrationConfig(BaseModel):
    
    filtration_threshold: float    # minimum quality score (0 to 1) a question needs to pass (DeepEval: synthetic_input_quality_threshold)
    max_quality_retries: int       # how many times a failing question is regenerated
    filtration_critic_model: str   # the model that scores the questions (DeepEval: critic_model)
    
    model_config = {"extra": "forbid"}


# ---------------------------------------------------------------------
# SECTION golden_dataset.evolution_config: how questions are rewritten to be harder or more varied
# (feeds DeepEval's EvolutionConfig in generate_goldens.py)
# ---------------------------------------------------------------------
class EvolutionConfig(BaseModel):
    
    num_evolutions: int            # how many rewrite rounds each question goes through
    evolutions: dict[str, float]   # {evolution name: probability}. generate_goldens.py reads exactly these four keys:
                                   # multicontext, concretizing, constrained, comparative. The probabilities should add up to 1.
                                   # This type only checks "text keys with decimal values". A missing or misspelled key
                                   # shows up later as a KeyError in generate_goldens.py.
    
    model_config = {"extra": "forbid"}


# ---------------------------------------------------------------------
# SECTION golden_dataset.context_construction_config: how documents become contexts for the questions
# (feeds DeepEval's ContextConstructionConfig in generate_goldens.py)
# ---------------------------------------------------------------------
class ContextConstructionConfig(BaseModel):
    
    context_critic_model: str      # the model that scores chunk quality (DeepEval: critic_model)
    max_contexts_per_document: int # most contexts built from one document. With 1, you get about one golden per file.
    context_threshold: float       # minimum chunk quality score (0 to 1) (DeepEval: context_quality_threshold)
    max_context_retries: int       # how many times it tries to sample a good chunk (DeepEval: max_retries)
    context_chunk_size: int        # tokens per chunk when building contexts (DeepEval: chunk_size)
    context_chunk_overlap: int     # overlap between these chunks (DeepEval: chunk_overlap)
    
    model_config = {"extra": "forbid"}


# ---------------------------------------------------------------------
# SECTION golden_dataset: everything for generate_goldens.py (read as params_config.golden_dataset)
# ---------------------------------------------------------------------
class GoldenDatasetConfig(BaseModel):
    
    dataset_model: str                 # the model that writes the questions and expected answers
    max_goldens_per_context: int       # how many questions are written for each context
    golden_dataset_filename: str       # file name WITHOUT the extension; saved as <name>.json. Also read by generate_eval_dataset.py.
    filtration_config: FiltrationConfig                          # nested section
    evolution_config: EvolutionConfig                            # nested section
    context_construction_config: ContextConstructionConfig       # nested section
    
    model_config = {"extra": "forbid"}


# ---------------------------------------------------------------------
# SECTION evaluation_dataset: the test cases file (read as params_config.evaluation_dataset)
# ---------------------------------------------------------------------
class EvaluationDatasetConfig(BaseModel):
    
    evaluation_dataset_filename: str   # file name WITHOUT the extension; written by generate_eval_dataset.py, read by evaluate_rag_app.py
    
    model_config = {"extra": "forbid"}
   
    
# ---------------------------------------------------------------------
# SECTION evaluation.async_config: how the evaluation runs in parallel
# (feeds DeepEval's AsyncConfig in evaluate_rag_app.py)
# ---------------------------------------------------------------------
class AsyncConfig(BaseModel):
    
    throttle_value: int    # seconds to wait between starting test cases. It is an int, so whole seconds only
                           # (0.5 would be rejected; change the type to float if you want fractions).
    max_concurrent: int    # how many test cases run at the same time
    
    model_config = {"extra": "forbid"}


# ---------------------------------------------------------------------
# SECTION evaluation.display_config: where the evaluation results and reports are saved
# (used to build the folders for DeepEval's DisplayConfig in evaluate_rag_app.py)
# ---------------------------------------------------------------------
class DisplayConfig(BaseModel):
    
    results_dir: str    # folder name for the saved results, created inside <root>/reports/
    report_dir: str     # folder name for the report file, created inside <root>/reports/
    
    model_config = {"extra": "forbid"}
    
    
# ---------------------------------------------------------------------
# SECTION evaluation: everything for evaluate_rag_app.py (read as params_config.evaluation)
# ---------------------------------------------------------------------
class EvaluationConfig(BaseModel):
    
    judge_llm: str                 # the judge model used by all the metrics
    async_config: AsyncConfig      # nested section
    display_config: DisplayConfig  # nested section
    
    
    model_config = {"extra": "forbid"}


# ---------------------------------------------------------------------
# TOP LEVEL: the whole params.yaml (parameter_config.py validates the yaml against this class)
# ---------------------------------------------------------------------
class Params(BaseModel):
    
    rag_app: RagAppConfig
    golden_dataset: GoldenDatasetConfig
    evaluation_dataset: EvaluationDatasetConfig
    evaluation: EvaluationConfig
    
    model_config = {"extra": "forbid"}


# =====================================================================
# OPTIONS TO MAKE THE RULES STRONGER (not used above; examples you can copy)
#
#   from typing import Literal
#   from pydantic import BaseModel, ConfigDict, Field, field_validator
#
#   - a settings-class options object with editor help (the dict form above does the same):
#       model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
#       strict=True  -> strict checking built into the class (then strict=True is not needed in parameter_config.py)
#       frozen=True  -> the settings cannot be changed after loading (good for a config)
#
#   - allow only certain words (a typo is then an error):
#       search_type: Literal["similarity", "mmr", "similarity_score_threshold"]
#       prompt_label: Literal["production", "staging", "latest"]
#
#   - number limits:
#       k: int = Field(gt=0)                              # greater than 0
#       filtration_threshold: float = Field(ge=0, le=1)   # between 0 and 1
#
#   - a default value makes the setting optional in the yaml:
#       contextual_compression: bool = False
#
#   - check the evolutions dict (right keys, probabilities add up to 1), inside class EvolutionConfig:
#       @field_validator("evolutions")
#       @classmethod
#       def check_evolutions(cls, value):
#           if set(value) != {"multicontext", "concretizing", "constrained", "comparative"}:
#               raise ValueError("evolutions needs exactly: multicontext, concretizing, constrained, comparative")
#           if abs(sum(value.values()) - 1) > 1e-6:
#               raise ValueError("evolution probabilities must add up to 1")
#           return value
# =====================================================================