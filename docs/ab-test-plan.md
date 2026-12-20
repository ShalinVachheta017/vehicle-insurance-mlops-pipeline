# A/B test plan: do model-ranked calls sell more policies?

Status: **plan only**. It needs a real sales campaign.

## Question
The model predicts interest, not whether a call changes anything. Two things to learn:
1. Does calling the model's top customers sell more than calling customers picked by the
   current method?
2. Does a call cause sales that would not have happened anyway?

## Design
| Group | Who | Action |
|---|---|---|
| A: model | Top of the model's ranking | Call |
| B: current method | Picked as today (or by the rule: not insured and had damage) | Call |
| C: holdout | Random 10% of each group's selected customers | No call |

Randomise eligible customers between A and B before selecting. Same script, agents,
period and call budget. Group C shows how many would buy without a call (question 2).

## Metrics
- Primary: policies sold per 100 selected customers, within 60 days.
- Guardrails: complaints, opt-outs, sales mix by age group and gender.

## Sample size per group
Two-sided test, 5% significance, 80% power. Baseline is the conversion rate in B.

| Baseline conversion | Detect +10% | Detect +20% |
|---|---|---|
| 2% | 80,681 | 21,108 |
| 5% | 31,233 | 8,158 |
| 10% | 14,751 | 3,841 |

"+20%" means relative, for example 5% to 6%. Comparing A with its holdout C needs its own
calculation, because C is small.

## Rules decided before starting
Fix the sample size and end date in advance and do not stop early on a good-looking
number. Check the group sizes match the planned split. Report the result even if the
model loses.

## Tool
`scripts/ab_test.py` works out the group size, assigns customers to the groups and reads the
results. It has only been used on simulated sales.

## Later: uplift modelling
With called and not-called outcomes from this test, a model can target customers whose
answer a call is likely to change.
