# Which customers should we call? A vehicle insurance project

[![Tests](https://github.com/ShalinVachheta017/vehicle-insurance-mlops-pipeline/actions/workflows/tests.yaml/badge.svg)](https://github.com/ShalinVachheta017/vehicle-insurance-mlops-pipeline/actions/workflows/tests.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-tested%20in%20CI-blue.svg)](Dockerfile)
[![AWS](https://img.shields.io/badge/AWS-S3%20%7C%20ECR%20%7C%20EC2-orange.svg)](#running-on-aws)

An insurance company has 381,000 health insurance customers. It wants to sell them car
insurance too. But only 12 out of 100 are interested.

My model sorts all customers, from most likely to least likely. **If the sales team calls
only the first 28 out of 100, they reach about 75% of the interested customers.**

**Why it matters:** a company cannot call everyone. A good list means fewer wasted calls.

**Tools:** Python, scikit-learn, FastAPI, MongoDB, Docker, GitHub Actions, AWS (S3, ECR, EC2).

[![Short video: the project in 30 seconds](docs/video/overview-30s.gif)](https://cdn.jsdelivr.net/gh/ShalinVachheta017/vehicle-insurance-mlops-pipeline@e06277b16d5df4ce203ae561c3cbd09b2e389ac6/docs/video/overview-30s.mp4)

*The project in 30 seconds. **Click the video to watch it with sound.** A [2 minute video](#2-minute-video) is at the end.*

## The business solution

**The problem.** The sales team has time for a limited number of calls. Today most of those
calls would go to people who do not want car insurance.

**The solution.** A call list. The customers who are most likely to say yes are at the top.
The team starts at the top and stops when the day is over.

**What it changes.** Take 1,000 customers. About 123 of them are interested. The team has time
for 280 calls:

| How the team chooses who to call | Interested customers reached |
|---|---|
| At random | 34 of 123 |
| Simple rule: no car insurance yet, and the car had damage before | 70 of 123 |
| **This model's list** | **92 of 123** |

**Is it worth the money?** I do not have the real prices, so I used a guess: one call costs
5 euros, 1 of 5 interested customers buys, and one policy brings 300 euros of profit. Then a
call pays back when the chance is above 8.3%. On the 95,278 test customers, calling everyone
above that chance would bring about 464,000 euros. Calling all of them would bring about
224,000. A company must put in its own prices.

## Data

[Health Insurance Cross Sell Prediction](https://www.kaggle.com/datasets/anmolkumar/health-insurance-cross-sell-prediction)
by Anmol Kumar on Kaggle, licence GPL 2 (as shown by Kaggle). It has 381,109 customers.

## Results

I split the 381,109 customers into two groups:

- **285,831 customers (75%)** to train the model
- **95,278 customers (25%)** to test it. The model never saw them during training.

All results below come from the test group.

| What I measured | Result | What it means |
|---|---|---|
| Recall | 76% | It finds 76 of 100 interested customers |
| Precision | 33% | 33 of 100 calls reach an interested customer |
| F1 | 0.46 | One number that combines recall and precision |
| ROC AUC | 0.86 | How well it sorts customers (0.5 is guessing, 1.0 is perfect) |

![Chart: how many interested customers we reach when we call more people](docs/figures/call_budget.png)

- A simple rule ("no insurance yet, and the car had damage before") reaches only 57% with
  the same number of calls.
- Take the first 10% of the list. These customers say "interested" 3 times more often than average.

"Interested" means the customer said yes to a question. It does not mean they bought.

**Why 75% and 76%?** The app says "yes" to 28.4 of 100 customers, so it reaches 76% of the
interested ones. If you call exactly 28 of 100, you reach about 75%.

## How it works

```mermaid
flowchart LR
    A[(Database)] --> B[Load data] --> C[Check data] --> D[Prepare data] --> E[Train model]
    E --> F{Better than the<br/>old model?}
    F -- yes --> G[(Save new model)]
    F -- no --> H[Keep old model]
    G --> I[Web app]
    G --> J[Call list]
```

1. The data comes from MongoDB, a database.
2. The program checks the data and trains a model.
3. Both models are tested on the same customers. The new one is used only if it is clearly better.
4. The web app answers for one customer: yes or no, and how likely (for example 43%).
5. A script makes a sorted call list for all customers.

**The limit for "yes".** The model gives a number, for example 0.30. The app says "yes" above
a limit. The program finds this limit inside the training data: each time, one part of the
training data is kept aside, and the limit is checked on that part (cross-validation). The
test group is never used for this.

## A mistake I found and fixed

The first version showed a very good score. It was wrong.

Only 12% of customers are interested. To help the model learn, the program made extra
"interested" customers (a method called SMOTEENN). The mistake: it also did this in the
**test data**. So half of the test customers were "interested". The test became too easy.

| | F1 score |
|---|---|
| Old model, changed test data | 0.93 (wrong) |
| Old model, real test data | 0.43 |
| New model, real test data | 0.46 |

This is called **data leakage**. You can see it yourself with
[this script](scripts/reproduce_leakage.py).

## Few interested customers: what I tried

If a model always says "no", it is right 88% of the time. But it finds nobody. So I do not
use accuracy.

| Method | Result |
|---|---|
| Give interested customers more weight | Not better. Not used. |
| Make extra interested customers (SMOTEENN) | A little worse. Not used. |
| Make artificial data | Not better. Not used. |
| **Use real data and choose a better limit for "yes"** | **Used** |

More details: [model comparison](docs/model-comparison.md).

## Where the signal comes from

The model is only a little better than a simple one. A basic model (logistic regression)
gets ROC AUC 0.84 to 0.85 (it depends on how the data is prepared), and my model gets 0.86.
Most of the information is in two facts: does the customer already have insurance, and was the
car damaged before. So the main value of this project is honest testing and a clear call list.

## Old version and new version

| What I found | What I changed | What the business gets |
|---|---|---|
| The test data had invented customers, so the score looked great (F1 0.93) | Test only on real customers | A true number to plan with (F1 0.43 for the old model, 0.46 now) |
| The chances were three times too high: 37% on average, but only 12% are interested | Train on real data only, and choose the limit for "yes" inside the training data | "30% chance" really means about 30 of 100, so you can compare a call with its cost |
| It called 41 of 100 customers, and 28 of 100 calls were useful | New model and new limit | It calls 28 of 100 customers, and 33 of 100 calls are useful. It reaches 76% of the interested customers. The old one reached 93%, with many more calls |
| My new model also had a gap: it reached only 11% of the interested customers aged 25 or under | The call list can keep a minimum number of calls for every age group | With a 5% minimum, 31% are reached. The cost is about 36 fewer interested customers of 8,894 |
| A new model was accepted too easily, even if the old one had an error | Both models are tested on the same customers. The gain must be larger than luck | A worse model does not go live by accident |
| Nobody would notice if the customers changed | A monitoring script checks new customers, predictions and confidence | An early warning, before the sales results arrive |
| The app downloaded the model for every request, and anyone could start training | The app loads the model once, training runs separately, and a password is possible | A faster and safer app |
| No tests before a release | Tests run first, and a bad release can be undone | Fewer broken releases |

**How much better is the model itself?** Only a little. With the same number of calls as the
old one, it finds 10,977 interested customers instead of 10,880. The big gain is that the
numbers are now true. I also tried 40 other settings, and they gave no real gain
([details](docs/model-comparison.md)).

## More details

- **Speed:** on my computer, the app answers about 135 requests per second. Scoring all
  381,000 customers takes about 6 seconds.
- **System design:** how to grow the system and watch it for problems.
  [System design](docs/system-design.md)
- **Monitoring:** `scripts/monitor.py` compares new customers with the training customers and
  warns when something changed. You start it by hand today.
- **A/B test (not done with real customers):** call one group chosen by the model and one group
  chosen the old way. Then compare the sales. `scripts/ab_test.py` plans the group size, makes
  the groups and reads the result. [A/B test plan](docs/ab-test-plan.md)
- **Model card:** why the model says yes or no, what a call costs, and which customers it
  misses. [Model card](docs/model-card.md)

## Running on AWS

GitHub Actions packs the app with Docker. It saves the package in Amazon ECR and runs it on
an Amazon EC2 server. The model is stored in Amazon S3.

The app was deployed on AWS. The pictures below are from that deployment (January 2026).

| Release on GitHub | App running on the AWS server |
|---|---|
| ![GitHub Actions release](docs/deployment/github-actions-deploy.png) | <img src="docs/deployment/app-on-ec2.png" alt="App on the AWS server" width="260"> |

| Server (EC2) | App packages (ECR) | Saved model (S3) |
|---|---|---|
| ![EC2 server](docs/deployment/ec2-instance.png) | ![ECR packages](docs/deployment/ecr-images.png) | ![S3 model](docs/deployment/s3-model.png) |

## Try it on your computer

You do not need AWS or a database.

```bash
git clone https://github.com/ShalinVachheta017/vehicle-insurance-mlops-pipeline.git
cd vehicle-insurance-mlops-pipeline
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/evaluate_local.py notebook/data.csv --save artifact/local_model.pkl
$env:LOCAL_MODEL_PATH="artifact/local_model.pkl"; python app.py
# macOS/Linux: LOCAL_MODEL_PATH=artifact/local_model.pkl python app.py
```

Then open `http://localhost:5000` in your browser.

Make a call list of 100,000 customers, with at least 5% of every age group:

```bash
python scripts/score_customers.py notebook/data.csv artifact/local_model.pkl --calls 100000 --min-share 0.05 > calls.csv
```

For the database and AWS, see the [setup guide](docs/setup.md).

## Run it with Docker

First make the model file with the commands above. Then:

```bash
docker build -t vehicle-insurance-mlops .

# PowerShell, macOS and Linux
docker run -p 5000:5000 -v "${PWD}/artifact/local_model.pkl:/app/artifact/local_model.pkl:ro" -e LOCAL_MODEL_PATH=artifact/local_model.pkl vehicle-insurance-mlops
```

| Docker image | Size |
|---|---|
| Download (compressed) | about 177 MB |
| On disk (unpacked) | about 580 MB |
| Python libraries | 427 MB of it |
| My code | less than 1 MB of it |
| Memory while running | about 123 MB |

The image has no data, no model and no passwords inside. It runs as a normal user, not as
administrator. Newer Docker versions show about 760 MB, because they also count the compressed
copy.

## Limits

- Without a minimum for each age group, the model almost never picks customers aged 25 or
  younger, or older than 65. A real company must check if this is fair and legal.
- It tells who is interested. It does not tell if a phone call changes their decision.
- The data is from one point in time. I could not test it on later data.
- After a new model is saved, you must restart the app to use it.

## Next steps

1. Use MLflow to record experiments and model versions.
2. Make the AWS deployment safer (short-lived keys instead of saved keys).
3. Run the monitoring and the call list every night, and send warnings.
4. Do the A/B test with real customers.
5. Load a new model without restarting the app.

## 2 minute video

*Click the video to watch it with sound.*

[![Video: the full project in 2 minutes](docs/video/technical-2min.gif)](https://cdn.jsdelivr.net/gh/ShalinVachheta017/vehicle-insurance-mlops-pipeline@e06277b16d5df4ce203ae561c3cbd09b2e389ac6/docs/video/technical-2min.mp4)

## License

The code is MIT, see [LICENSE](LICENSE). The data has its own licence, see [Data](#data).
