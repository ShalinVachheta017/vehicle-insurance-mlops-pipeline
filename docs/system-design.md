# ML system design

**Built** means it is in this repository and tested. **Planned** means it is a design only.

## 1. Problem and requirements

A sales team has limited calls and needs to know whom to call first.

| Requirement | Target (proposed) | Why |
|---|---|---|
| Ranked list for all customers | Refreshed nightly | Customer attributes change slowly |
| Single lookup | p95 under 200 ms | An agent may ask during a call |
| Availability of lookups | 99.5% in business hours | A missed lookup is not safety critical |
| Traceability | Every answer names its model version | Audit and debugging |
| Fairness | Contact rate by age reviewed every release | Known gap, see the model card |

**Scale.** 381,000 customers. Scoring all of them takes about 6 seconds on one machine, and
one API process serves about 135 requests/s. This problem does not need a cluster; the
design work is in correctness, releases and monitoring.

## 2. Architecture

```mermaid
flowchart TB
    subgraph Offline
      DB[(MongoDB)] --> VAL[Validate] --> TRAIN[Train] --> GATE{Beats current<br/>model?}
      GATE -- yes --> REG[(Model store S3)]
    end
    subgraph Online
      REG --> API1[API container]
      REG --> API2[API container]
      LB[Load balancer] --> API1
      LB --> API2
    end
    REG --> BATCH[Nightly scoring] --> LIST[(Ranked list)] --> CRM[Sales tool]
    AGENT[Agent] --> LB
    API1 --> LOG[(Logs)]
    API2 --> LOG
    BATCH --> LOG
    LOG --> MON[Dashboards, alarms, drift report]
    CRM --> OUT[(Call outcomes)] --> DB
```

The feedback edge (call outcomes back to the database) is what turns a one-off model into a
system. It does not exist yet.

## 3. Key decisions

| Decision | Choice | Alternative and why not |
|---|---|---|
| Serving | Batch first, API for lookups | Real-time only: pays for latency nobody needs |
| Model file | Preprocessing and model in one artifact, shared encoding function | Separate services: more places for skew |
| Feature store | None | Eight stable attributes read from one table do not justify it |
| Streaming | None | No event changes a customer's score within minutes |
| Orchestration | One Python pipeline, started by hand | Airflow or Step Functions once it runs on a schedule |
| Compute | One EC2 instance now; two containers on ECS Fargate later | Kubernetes: more to operate than this needs |

## 4. Latency and throughput (measured)

One process on a 32-thread desktop, load client on the same machine, 1,000 requests per run,
no errors. These are not cloud numbers.

| Concurrent clients | Default threads | | `OMP_NUM_THREADS=1` | |
|---|---|---|---|---|
| | requests/s | p95 ms | requests/s | p95 ms |
| 1 | 45 | 35 | 47 | 33 |
| 4 | 97 | 50 | 136 | 42 |
| 16 | 97 | 184 | 133 | 150 |

Past four clients, requests only queue. Starting many threads to score one row costs more
than it saves, so the image uses one.

## 5. Scaling plan (planned)

| Stage | Trigger | Change |
|---|---|---|
| 0, now | Demo | One container |
| 1 | Needs to survive a restart or a failed host | Two containers behind a load balancer |
| 2 | p95 above 200 ms or CPU above 60% for 5 minutes | Autoscale on request count per container |
| 3 | Batch no longer fits its window | Split the customer file into chunks, one job each |

The API keeps no state, so adding containers needs no code change. Predicting and then
asking for the probability runs the model twice; doing it once is the first speed-up if
latency ever matters.

## 6. Observability

Four layers. Each needs a signal, a threshold and an action.

| Layer | Signals | Alert (proposed) | Action | State |
|---|---|---|---|---|
| Service | Request rate, errors, p95, restarts | 5xx above 1% for 5 min, or p95 above 200 ms | Roll back or scale | Logs built; dashboard planned |
| Data | Missing values, unknown categories, PSI per column | PSI above 0.25, or validation failures | Check the source before retraining | Report built; schedule planned |
| Model | Share of "yes", probability distribution, model version | "Yes" share moves more than 5 points week on week | Compare with the last release | Log built; alert planned |
| Business | Calls made, policies sold, lift over random, contact rate by age | Lift below 2 in the top 10% | Review targeting | Needs outcome data |

A sketch for AWS: the container's JSON logs go to CloudWatch Logs, metric filters turn
them into counts and latencies, alarms notify by SNS, and a scheduled job (EventBridge)
runs the drift report and writes the result to S3.

**Tracing** is a request ID today. Timed spans around loading, encoding and predicting
(OpenTelemetry) are worth adding when there is more than one service.

## 7. Retraining and releases

- **Retrain** monthly, or when drift or a lift drop is confirmed. An alert starts a review,
  never an automatic release.
- **Gate:** minimum F1, then a better average precision than the current model on the same
  fixed test rows, also at the low end of the 95% range. Any comparison error stops the run. *Built.*
- **Deploy:** tests, image tagged with the commit, `/ready` check, previous image restored
  if it fails. *Built; rollback checked only against a fake Docker.*
- **Shadow, then canary:** score with both models silently, then send a small share of
  traffic to the new one. *Planned.*
- **Model registry:** numbered versions with the data snapshot and metrics. *Planned; today
  S3 holds one `model.pkl`.*

## 8. Failure modes

| Failure | What happens now | Better |
|---|---|---|
| Model cannot load | `/ready` returns 503, deploy rolls back | Keep the last good model cached |
| S3 unreachable after start | Predictions continue from memory | - |
| Bad input | 422 with a clear message | - |
| Training data breaks the schema | The run stops before training | Alert the owner |
| Instance dies | Outage | Two containers (stage 1) |
| Overwritten model file | Previous model is lost | Versioned keys or S3 versioning |

## 9. Security and cost (planned)

- GitHub OIDC for the workflow and an instance role for EC2, instead of long-lived keys.
- Put the API behind HTTPS and authentication; restrict SSH to known addresses.
- A model file is a pickle and can run code, so only the training job may write to the bucket.
- The main cost drivers are the always-on instance, load balancer and database, not the
  model. Check live prices before quoting any figure.

## 10. Build order

1. S3 versioning, OIDC and instance role, when AWS is set up again.
2. CloudWatch logs and two alarms (errors, latency).
3. Scheduled nightly scoring and drift report.
4. Outcome capture from calls, then the [A/B test](ab-test-plan.md).
5. Model registry, second container, autoscaling.
