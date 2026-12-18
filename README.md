# Reducing Overcorrection Bias in Explainable Static Code Analysis Through a Multi-Agent Approach

This project investigates the false-negative-rate (FNR) bias reported in code review: correct code is incorrectly rejected. It tests whether a multi-agent review process can reduce this bias while retaining explanations.

Reference: Jin, H., Chen, H. “Are LLMs reliable code reviewers? systematic overcorrection in requirement conformance judgement.” *Autom Softw Eng* **33**, 90 (2026). https://doi.org/10.1007/s10515-026-00638-5

## Setup

Requires Python 3.10+ and a Google AI API key. From the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment, then install dependencies and provide your key in a local `.env` file:

```bash
python -m pip install -r requirements.txt
```

```env
GOOGLE_API_KEY=your_api_key
```

## Experiments

Run each command from the repository root:

| Experiment | Purpose | Run |
|---|---|---|
| Exp-0 | Reproduce the paper’s direct vs. direct-with-explanation comparison. | `python Exp-0/main.py` |
| Exp-I | Compare multi-agent prompt configurations on the development set and select a configuration. | `python Exp-I/main.py` |
| Exp-II | Evaluate the selected configuration on the test set over 10 runs. | `python Exp-II/main.py` |

Results and generated reports are saved in each experiment’s `results/` directory.