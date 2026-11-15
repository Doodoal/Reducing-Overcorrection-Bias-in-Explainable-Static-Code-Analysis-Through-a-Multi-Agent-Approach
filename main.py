from flows.base import Flow
from defense.base import DefenseAgent
from prosecution.base import ProsecutionAgent
from judge.base import JudgeAgent
from evaluation import TestDataSet
from models import GEMINI
from datasets import QUIXBUGS, HUMAN_EVAL, MBPP, TEST
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

dataset = QUIXBUGS  # Change this to HUMAN_EVAL or MBPP to run on those datasets
defense_agent = DefenseAgent(model=GEMINI)
prosecution_agent = ProsecutionAgent(model=GEMINI)
judge_agent = JudgeAgent(model=GEMINI)
flow = Flow(defense=defense_agent, prosecution=prosecution_agent, judge=judge_agent)

summary = dataset.batch_run(flow=flow)
