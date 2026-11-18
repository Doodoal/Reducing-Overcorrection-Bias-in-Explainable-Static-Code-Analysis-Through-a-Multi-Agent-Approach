from dotenv import load_dotenv

from datasets import QUIXBUGS, HUMAN_EVAL, MBPP, TEST
from defense import prompts as defense_prompts
from judge import prompts as judge_prompts
from prosecution import prompts as prosecution_prompts
from experiments import Experiment, grid, run_experiments
from models import GEMINI

load_dotenv()  # Load environment variables from .env file



DATASET = TEST  # Change this to HUMAN_EVAL or MBPP to run on the full datasets


# Each Experiment is one configuration to evaluate. Change the dataset to
# QUIXBUGS, HUMAN_EVAL or MBPP to run on the full datasets.
EXPERIMENTS = [
    Experiment(name="Baseline", dataset=DATASET, model=GEMINI),
    Experiment(name="Baseline with detailed judgement", dataset=DATASET, model=GEMINI, judge= judge_prompts.WITH_STEPS),
    Experiment(name="Fully explainable baseline", dataset=DATASET, model=GEMINI, prosecution=prosecution_prompts.WITH_EXPLANATION),
    Experiment(name="Fully explainable baseline with detailed judgement", dataset=DATASET, model=GEMINI, judge= judge_prompts.WITH_STEPS, prosecution=prosecution_prompts.WITH_EXPLANATION)
]

# Or every combination of some options, e.g.:
# EXPERIMENTS = grid(
#     datasets=[QUIXBUGS, HUMAN_EVAL],
#     models=[GEMINI, OPENAI],
#     defense=[defense_prompts.BASELINE, defense_prompts.WITH_SYSTEM_PROMPT],
# )

if __name__ == "__main__":
    run_experiments(EXPERIMENTS)
