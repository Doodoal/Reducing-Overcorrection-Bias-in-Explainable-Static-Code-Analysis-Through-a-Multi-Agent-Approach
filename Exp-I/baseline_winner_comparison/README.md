# Baseline vs winner: a focused analysis of Exp-I

This folder compares two Experiment I combinations, using **only Exp-I (development-set) results**:

| Component | Baseline | Winner (selected in Exp-I, see `Exp-II/config.py`) |
|---|---|---|
| Defense prompt | `baseline` | `evidence_based` |
| Prosecution prompt | `baseline` | `structured_reasoning` |
| Judge prompt | Direct QA | Direct QA |
| Judge order | Defense first | Prosecution first |
| Judge bias awareness | Unaware | Aware |

The project's research questions are re-asked with the **baseline as the reference** and the **winner as the candidate
improvement**. Exp-II showed that the structured-reasoning prosecution agent alone did better than the full flow.
This analysis checks whether that was already visible in Exp-I, and where the winner's gain over the baseline comes
from.

Run from the project root: `python Exp-I/baseline_winner_comparison/analysis.py`. It writes
[results/README.md](results/README.md) (all tables) and [results/report.html](results/report.html) (tables and
interactive charts). Data: 210 development tasks × 2 solutions = 420 paired evaluations, the same task set as the Exp-I
report. Tests: exact two-sided McNemar on the same instances, Holm-Bonferroni within each question, α = 0.05.
FNR = correct code rejected, FPR = buggy code accepted.

> **Caveat.** The winner was selected on these same data, so its advantage over the baseline is an optimistic
> in-sample estimate. This analysis explains why it won on the development set. It is not an independent evaluation.

## Headline

| Flow | FNR | FPR | Balanced accuracy |
|---|---:|---:|---:|
| Baseline | 0.3952 | 0.0619 | 0.7714 |
| Winner | 0.2190 | 0.0571 | 0.8619 |

The winner flow lowers FNR by 0.1762: it fixes 42 correct-code instances and breaks 5 (p < 0.0001). FPR does not change
(2 instances fixed, 1 broken, p = 1.0).

## RQ1: How do the prompting techniques influence the FNR and FPR of the individual agents?

| Agent | Baseline prompt → winner prompt | FNR | FPR | Verdict |
|---|---|---|---|---|
| Defense | `baseline` → `evidence_based` | 0.3810 → 0.3810 (5 fixed, 5 broken) | 0.0571 → 0.0571 | No difference |
| Prosecution | `baseline` → `structured_reasoning` | 0.3952 → **0.1714** (53 fixed, 6 broken, p < 0.0001) | 0.0667 → 0.0667 | FNR improves; FPR unchanged |

The whole agent-level gain comes from the **structured-reasoning prosecution prompt**. It cuts the prosecution's FNR by
more than half and leaves its FPR unchanged. The evidence-based defense prompt gives a different verdict on only 10 of
the 420 evaluations, and those changes cancel out.

The structured prompt also swaps the agents' roles. In the baseline, both agents reject correct code at about the same
rate (0.38 and 0.40). In the winner, the prosecution is the *least* overcorrecting agent (0.17) and the defense is the
most (0.38).

## RQ2: How do judge prompting strategies influence the FNR and FPR of the flow?

Both combinations use Direct QA; the winner judge adds *prosecution first* and *bias awareness*. To separate the judge
from the agents, the two judges are compared with the agent pair held fixed. All of these combinations are in Exp-I.

| Agents | Baseline judge → winner judge: adjudication accuracy | Flow FNR | Flow FPR |
|---|---|---|---|
| Baseline agents (23 disagreements) | 0.4348 → 0.6522 | 0.3952 → 0.3714 (5 fixed, 0 broken; p Holm = 0.375) | 0.0619 → 0.0619 |
| Winner agents (56 disagreements) | 0.6607 → 0.7321 | 0.2429 → 0.2190 (5 fixed, 0 broken; p Holm = 0.375) | 0.0524 → 0.0571 |

- The winner judge's effect is **consistently positive but small, and not significant**: −0.0238 FNR under either agent
  pair. The judge only acts on the 23 to 56 disagreements, which caps how much it can change the flow.
- **Order matters more than awareness.** Moving the winner judge back to defense-first raises FNR significantly
  (+0.0476: 1 instance fixed, 11 broken, p Holm = 0.038). Removing awareness changes almost nothing (+0.0048).
- **The awareness note points at the wrong agent.** It tells the judge that the *prosecution* tends to overcorrect, but
  with the winner's agents it is the defense that overcorrects. Of the 50 correct-code disagreements in the winner, the
  defense rejected the code in 47. The judge sided with the defense in 10 of them and turned a correct acceptance into
  a false negative. Under the winner's agents, adding awareness alone (keeping defense first) *lowers* adjudication
  accuracy, from 0.6607 to 0.5714.

## RQ3: Does the multi-agent flow improve FNR and FPR?

| Comparison | FNR (agent → flow) | FPR (agent → flow) | Verdict (Holm, α = 0.05) |
|---|---|---|---|
| Baseline flow vs baseline defense | 0.3810 → 0.3952 | 0.0571 → 0.0619 | No difference |
| Baseline flow vs baseline prosecution | 0.3952 → 0.3952 | 0.0667 → 0.0619 | No difference |
| Winner flow vs winner defense | 0.3810 → 0.2190 (37 fixed, 3 broken) | 0.0571 → 0.0571 | **FNR improves** |
| Winner flow vs winner prosecution | 0.1714 → 0.2190 (**0 fixed, 10 broken**, p Holm = 0.018) | 0.0667 → 0.0571 (2 fixed, 0 broken, n.s.) | **FNR degrades** |
| Winner flow vs baseline defense | 0.3810 → 0.2190 | 0.0571 → 0.0571 | FNR improves |
| Winner flow vs baseline prosecution | 0.3952 → 0.2190 | 0.0667 → 0.0571 | FNR improves |

- **The baseline flow does not improve on its own agents.** Its judge gets only 10 of the 23
  disagreements right (0.4348).
- **The winner flow beats every baseline agent and its own defense, but it is significantly worse than its own
  prosecution agent on FNR.** On correct code the flow never fixes a prosecution error and breaks 10 correct
  acceptances. The only offsetting gain is 2 buggy solutions caught (FPR 0.0667 → 0.0571), which is not significant.
- So the Exp-II finding was **already present in Exp-I**: the structured-reasoning prosecution agent alone had a lower
  FNR (0.1714) than the selected flow (0.2190) on the development set. Exp-I ranked only flows, so this single agent
  was never a candidate in the selection.

## Where the improvement comes from

Each factor was changed on its own, starting from either combination (16 Exp-I combinations, judge technique fixed to
Direct QA):

| Factor | Added to baseline (FNR 0.3952 →) | Removed from winner (FNR 0.2190 →) | Mean effect over the other 8 settings |
|---|---|---|---:|
| Prosecution prompt → `structured_reasoning` | **0.2667** (p < 0.0001) | **0.4048** (p < 0.0001) | **−0.1339** |
| Judge order → prosecution first | 0.3714 (n.s.) | 0.2667 (p = 0.038) | −0.0161 |
| Defense prompt → `evidence_based` | 0.4143 (n.s.) | 0.2429 (n.s.) | −0.0054 |
| Judge awareness → aware | 0.3714 (n.s.) | 0.2238 (n.s.) | −0.0042 |

The prosecution prompt accounts for almost all of the baseline-to-winner FNR reduction. Prosecution-first order is
the only other factor with a measurable effect, and it is much smaller. The defense prompt and the awareness note
contribute essentially nothing.

## Take-aways

1. The improvement from baseline to winner is a **prompting effect, not a multi-agent effect**. The
   structured-reasoning prompt on one agent is what lowers FNR.
2. Once that agent is in place, the debate and the judge **cost FNR**: the judge can only overturn the best agent's
   correct acceptances. In exchange, it catches a couple of buggy solutions, which is not significant.
3. If the flow is kept, the bias-awareness note should match the agents actually used. With these prompts the defense,
   not the prosecution, is the overcorrecting agent. This is a hypothesis for future work; it was not tested here.
