from evaluation import TestDataSet
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

def get_path(dataset) -> Path:
    """
    Get the absolute path to a file in the dataset directory.
    """
    return BASE_DIR / "dataset" / dataset / f"{dataset}.jsonl"


TEST = TestDataSet("test.jsonl", "test-df")

QUIXBUGS = TestDataSet(get_path("quixbugs"), "quixbugs")
HUMAN_EVAL = TestDataSet(get_path("humaneval"), "human eval")
MBPP = TestDataSet(get_path("mbpp"), "mbpp")