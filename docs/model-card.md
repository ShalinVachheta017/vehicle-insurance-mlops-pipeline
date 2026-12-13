# Model card: vehicle insurance interest model

## What it does
Estimates the probability that an existing health insurance customer says they are
**interested** in vehicle insurance, so a sales team can call the most likely first.
It does not predict a purchase, price a policy or decide who may be insured.
Do not use it for eligibility, pricing or claims.

## Model and data
- Gradient boosting (scikit-learn), decision threshold tuned by cross-validation.
- 8 inputs: age, region, previously insured, annual premium, sales channel, two vehicle
  age flags, past vehicle damage. Gender, vintage and driving license are not used.
- 381,109 customers, 12.3% interested. One static snapshot, so no time-based test.

## Performance on 95,278 untouched test rows
ROC AUC 0.858, average precision 0.369, F1 0.459, Brier 0.087.
Predicted and observed rates differ by less than 0.01 in every tenth of customers.

| Customers called, best first | Interested reached | Lift |
|---|---|---|
| 10% | 33% | 3.25 |
| 20% | 58% | 2.91 |
| 28% | 76% | 2.70 |
| 40% | 93% | 2.32 |

![Call budget](figures/call_budget.png)

## Cost of a call
**The costs are assumptions** (`config/business.yaml`): EUR 5 per call, 20% of interested
customers buy after a call, EUR 300 profit per policy. Because the probabilities are
calibrated, the rule is simple: call while `probability x 0.20 x 300 > 5`, that is above 0.083.

| Choice | Customers called | Profit on the test set |
|---|---|---|
| Call above 0.083 | 45% | EUR 464,000 |
| Call everyone | 100% | EUR 224,000 |

The answer depends heavily on the conversion rate: at 5% call 12% of customers, at 10%
call 36%, at 40% call 49%. Get the real figure before using this.

![Profit curve](figures/profit_curve.png)

## Why the model says what it says
![SHAP summary](figures/shap_summary.png)

Not being insured already and having had vehicle damage push the probability up most.
One customer, explained:

![SHAP for one customer](figures/shap_one_customer.png)

SHAP shows what the model used, not what causes a customer to be interested.

## Who it misses (calling the top 28%)

| Age | Interest rate | Called | Interested reached |
|---|---|---|---|
| 25 or under | 3.5% | 1% | 11% |
| 26-35 | 11.2% | 26% | 86% |
| 36-45 | 21.7% | 62% | 95% |
| 46-55 | 19.6% | 57% | 91% |
| 56-65 | 14.7% | 22% | 44% |
| Over 65 | 8.1% | 2% | 7% |

By gender: women 23% called and 75% reached, men 32% and 76%. Gender is not an input,
but other columns carry related information.

Interested people under 26 or over 65 are rarely called. A real insurer should decide
whether that is acceptable, for example with a minimum contact share per age group, and
get a legal review.

## Reproduce
`pip install -r requirements-dev.txt`, then `python scripts/model_report.py`.
