# 3. High-level system design (HLD)

[Start](01-project-corrections.md) · [Next — low-level design](04-low-level-design.md)

This is the proposed architecture. The online workload scores one customer at a time. Scheduled batch scoring ranks customers for outreach. Training and release jobs can tolerate retries. Interactive requests have a latency budget.

```mermaid
flowchart LR
    Client --> LB[Load balancer] --> API[Ready FastAPI replicas]
    DB[MongoDB] --> Snapshot[Versioned dataset in S3] --> Train[Training job]
    Train --> Gate[Compare incumbent and candidate]
    Gate -->|Accept| Registry[Immutable model and release manifest]
    Registry -->|Load on startup| API
    Registry --> Batch[Batch scoring job]
    Snapshot --> Batch
    API --> Telemetry[Central logs, metrics, traces]
    Train --> Telemetry
    Batch --> Scores[Prediction records]
    API --> Scores
    Scores --> Quality[Quality monitoring job]
    Labels[Delayed customer responses] --> Quality --> Telemetry
```

**Serving.** Begin on the existing EC2 environment with one warmed worker and measure its capacity. For the resilience demo, place ready replicas on separate hosts behind a load balancer. A replica receives an immutable model version at deployment. A registry outage delays new replicas while warmed replicas continue scoring. Keep synchronous inference off the async event loop and bound concurrent work. Return a retryable overload response when capacity is exhausted.

**Training and release.** A scheduled or approved job reads a frozen snapshot, produces a uniquely identified candidate, and records metrics and parameters. Promotion has one writer at a time. A successful evaluation creates a release binding the model and image. Roll it out to a small share of traffic, compare service errors and latency, then expand or restore the previous release.

**Capacity and cost.** Use 25 requests/s and p95 below 200 ms as initial demo targets. Record the machine type, model size, memory per worker, test duration, and achieved throughput. Measure sustainable requests/s per replica while meeting the latency target. Size for peak traffic with headroom and check that remaining replicas can absorb a failure. Report hosting cost per 1,000 successful predictions at measured utilization. These are proposed targets pending measurement.
