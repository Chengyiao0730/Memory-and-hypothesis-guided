"""Editable defaults for python run.py. Exported environment variables take precedence.
Keep API keys in the environment. Paths are relative to the project root.
"""
TASK = "catechol"          # catechol, peptide, drd2, hplc, suzuki, xgboost, svm
EXPERIMENT = "E0"          # e.g. E3 or E0,E3. EBase and E13 run separately.
PRESET = "paper"           # paper, pilot, smoke
ACTION = "train"           # plan, check, train, compare, plot
BACKEND = "auto"           # auto, core, simple, ebase, transfer_v3
RUN_NAME = ""              # choose a new name whenever the protocol changes
OUTPUT_DIR = "runs"
SEEDS = ""                 # e.g. 0-2 or 0,13,18. Empty uses the preset.
DEVICE = "cuda:0"
CPU_THREADS = 8
EMBED_BS = None            # auto by GPU memory for Qwen
ACTOR_BS = None
MODEL_DIR = "models/Qwen2.5-7B"   # Qwen base. For B2 set to your Qwen3-8B-Base directory.
EBASE_MODEL_DIR = ""       # default: models/<domain checkpoint name>
WARMUP_ROUNDS = 15         # paper and pilot. Smoke defaults to 0 to exercise the Planner.
FREE_CONTEXT = 0
# Leave optional switches at None to inherit the backend's protocol defaults.
USE_CHAT_TEMPLATE = None
USE_OUTLINES_DECODER = None
KEEP_OPT = None
FIXED_TEMP = None
PLOT_DPI = None             # Simple only
PLOT_ENABLED = None         # Simple only

# Remote OpenAI-compatible chat completions. The served model name must match.
PLANNER_BASE_URL = ""      # e.g. http://127.0.0.1:8000/v1
PLANNER_MODEL = ""
E4_BASE_URL = ""           # falls back to PLANNER_BASE_URL
E4_MODEL = ""
E5_BASE_URL = ""           # Simple only, requires CLOSED_PLANNER_API_KEY
E5_MODEL = ""
PLANNER_MODE = "remote"    # "local" only for the four core transfer tasks, paper E3
LOCAL_PLANNER_DIR = "models/Qwen3-4B"

# Core finite tables. "design" matches the final task adaptations for E0 and E3.
HPLC_MODE = "design"       # design, legacy, local
FEATURE_MODE = "design"    # Suzuki and XGBoost: design, legacy
SVM_MODE = "design"        # design, legacy
# DRD2 flags. IPO_GUARD and UCB_TOP also apply to the optional transfer_v3 implementation.
IPO_GUARD = 1
UCB_TOP = 1
STRUCT_PRIORITY = 1
RESIDUAL_CRITIC = 1        # transfer_v3 only

# Offline evaluation of one completed Catechol training shard
SOURCE_RUN = ""
SOURCE_EXPERIMENT = "E3"
E13_DRAWS = 256
