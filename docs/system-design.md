# System design

**Built** means it is in this repository and tested. **Planned** means it is not.

```mermaid
flowchart LR
    A[(MongoDB)] --> T[Training job]
    T --> V{Better than the<br/>current model?}
    V -- yes --> S[(S3 model)]
    V -- no --> K[Keep current model]
    S --> API[FastAPI containers]
    S --> BATCH[Batch scoring]
    BATCH --> L[Ranked call list]
    U[Single lookups] --> API
    API --> LOG[Logs: request and prediction]
```

## Real-time or batch?
Batch first. A sales team works from a ranked list, and customer data changes slowly.
`scripts/score_customers.py` read, scored, sorted and wrote all 381,109 rows in about
6 seconds. The API is for single lookups.

## Latency and throughput (measured)
One app process on a 32-thread desktop, load client on the same machine, 1,000 requests
per run, no errors. These are not cloud numbers.

| Concurrent clients | Default threads | | `OMP_NUM_THREADS=1` | |
|---|---|---|---|---|
| | requests/s | p95 ms | requests/s | p95 ms |
| 1 | 45 | 35 | 47 | 33 |
| 4 | 97 | 50 | 136 | 42 |
| 16 | 97 | 184 | 133 | 150 |

One process tops out near 135 requests/s. Starting many threads to score one row costs
more than it saves, so the image uses one. Past four clients, requests only queue.

## How to scale
The app is stateless: the model is loaded once from storage. Run more containers behind a
load balancer and scale on request rate or p95 latency. Planned, not load-tested.

## Where things run
| Thing | Where | State |
|---|---|---|
| Training | `python -m src.pipeline.training_pipeline`, outside the web app | Built |
| Model file | S3, or a local file with `LOCAL_MODEL_PATH` | Built |
| Data | MongoDB | Built |
| Images | ECR, tagged with the commit SHA | Built, not yet run with this workflow |

## Releases and rollback
- A new model must beat the current one on the same test rows, and any comparison error
  stops the run. **Built.**
- Deploy waits for tests, checks `/ready` (the model loads) and returns to the previous
  image if it fails. **Built**, rollback checked only against a fake Docker.
- Every answer carries `model_version`. **Built.**
- Shadow mode, a model registry with numbered versions and data snapshots. **Planned.**

## Monitoring
| Signal | How | State |
|---|---|---|
| Latency, errors | JSON request log | Built |
| Share of "yes", probabilities, model version | JSON prediction log | Built |
| Input drift | `scripts/drift_report.py` (PSI per column) | Built, run by hand |
| Dashboards, alarms, scheduled drift report | CloudWatch | Planned |
| Real quality | Compare predictions with outcomes weeks later | Needs outcomes |

A drift alert starts a review, not an automatic deployment.

## Security, when AWS is rebuilt
Use GitHub OIDC for the workflow and an instance role for EC2 instead of long-lived
access keys. A model file is a pickle and can run code, so only load files from a bucket
that nothing else can write to.
