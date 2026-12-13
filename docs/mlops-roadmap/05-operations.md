# 5. Operate, verify, and release

[Start](01-project-corrections.md) · [Previous — low-level design](04-low-level-design.md)

Use this as the final acceptance checklist. A checked item should link to a dated report, CI run, or release manifest. Proposed demo thresholds below must be measured on a named environment.

| Dashboard | Signals | Operator action |
|---|---|---|
| Serving | Traffic, p50/p95/p99 latency, 4xx and 5xx rates, rejected work, ready replicas, CPU and memory | Inspect by release. Follow a slow request into its trace and compare queue wait with inference time. |
| Releases and training | Active image and model, last successful job, snapshot freshness, stage durations, incumbent and candidate scores | Find the run by ID. Stop promotion after a failed comparison. Roll back a faulty deployment using the previous manifest. |
| Model quality | Missing fields, unknown categories, feature and score distributions, delayed label coverage, precision and lift at the outreach budget | Investigate drift by cohort. Check label maturity and coverage before concluding that quality fell. |

## Agreed v2.0 scope

The release requires corrected model evaluation and isolated training runs, versioned serving with readiness checks and independent training, and a tested CI/CD release and rollback path. Record the major results and verify the setup from a clean checkout. The required operational evidence is a single-instance prediction smoke test and a rollback to a known image/model pair.

Try Prometheus and Grafana if time permits. Start with a request counter and latency histogram on the API, scrape them with Prometheus, and graph request rate, server errors, and p95 latency in Grafana. Replay one synthetic cohort and compare dashboard counts with the client report. Record which monitoring backend was actually used.

The two-replica load test is an optional experiment. Synthetic traffic is its input. Run the same fixture against one replica, then two behind a load balancer, keeping client concurrency and host resources recorded. Kubernetes is deferred to a later version.

## Required release checklist

- [ ] Rebuild the baseline and candidate from a pinned snapshot. Publish split counts, natural holdout results, and an explanation of the README record count.
- [ ] Demonstrate that a weaker candidate, unavailable incumbent, and concurrent promotion attempt leave the last approved release recoverable. Verify a genuinely empty registry follows the documented first-release policy.
- [ ] Run a clean-environment CI job against the real HTTP routes. Check form/API prediction parity, invalid input, model readiness, response status, and request IDs.
- [ ] From a fresh clone of the release commit, install documented dependencies, supply documented environment variables, start the service, and replay a small known fixture. Record commands, commit, model version, expected and actual responses, and any manual prerequisites.
- [ ] Release a new version, verify it, then restore a previous image/model pair and smoke-test a known prediction.
- [ ] Update the README with the evaluation, serving smoke test, rollback result, and clean-checkout evidence. Mark optional experiments as completed or deferred.

## Optional experiment checklist

- [ ] Warm up the service, then sustain an illustrative 25 requests/s for ten minutes. Record achieved throughput, p95 latency, errors, memory, and cost assumptions. Initial objectives are p95 below 200 ms and fewer than 1% server errors. Count overload responses alongside errors.
- [ ] Repeat under higher load to identify saturation. Remove one replica during traffic and record recovery time, dropped requests, and the effect on latency. Use results to choose scaling thresholds.
- [ ] Exercise a service alert, for example server errors above 1% for five minutes with adequate request volume. Confirm who receives it and record detection, diagnosis, rollback, and recovery times.
- [ ] Replay a shifted input batch and verify the drift dashboard identifies the affected feature. With delayed or simulated labels, report label coverage and quality separately. Label simulations explicitly.
- [ ] For completed experiments, publish the dashboard example, load-test results, and incident summary. Link the evidence to the relevant employer requirements in [the market map](02-market.md).

The portfolio is complete when another engineer can reproduce a score, identify which release served it, diagnose a degraded service, and verify recovery using the repository and its recorded evidence.

## Synthetic traffic rehearsal before Kubernetes

From the repository root, generate three paired cohorts. These fixtures use invented values and the application's current HTML form contract. With the same seed, the drift cohort doubles only the premium. The invalid cohort supplies a nonnumeric age every tenth row. Save the inputs and results together in a fresh run directory.

```bash
run_dir=$(mktemp -d)
for scenario in baseline drift invalid; do
  python3 scripts/rehearse_serving.py generate --scenario "$scenario" --seed 42 > "$run_dir/$scenario.csv"
done
```

With a local service and a known model available on port 5000, replay the cohorts. Each output row records client latency, HTTP status, prediction outcome, and the server request ID. The replay uses closed-loop concurrency: a worker starts its next request when its current request completes. Measure elapsed wall time for achieved throughput.

```bash
for scenario in baseline drift invalid; do
  time python3 scripts/rehearse_serving.py replay "$run_dir/$scenario.csv" --workers 4 > "$run_dir/$scenario.jsonl"
done
```

1. **Monitoring.** For 1,000 baseline inputs expect 1,000 predictions. For the invalid cohort expect 100 responses with HTTP 422. Alert separately on 5xx, transport failures, and 200 responses missing a prediction. Compare median input premium between baseline and drift and verify the drift signal independently of the predicted class. Synthetic inputs have no observed customer labels. Use genuine delayed outcomes to assess business performance.
2. **Observability.** Choose a slow or failed row and find its request ID in server logs. Compare client and server durations. Add timed spans for model load, transformation, and prediction to locate bottlenecks. Save the trace or log query alongside the run.
3. **Scalability.** Repeat the identical baseline at 1, 4, and 16 workers. Record wall time, throughput, p95, errors, CPU and resident memory. Compare cold and warm runs. Repeat through a local load balancer with two independent replicas, then stop one during traffic. Check that surviving capacity meets the target. Local replicas share host resources.
4. **Rollback.** Once versioned releases exist, pin a known release A, record its image digest and model version, then route a small traffic share to staging release B. Trigger a controlled failure, verify the alert and switch back to A. Replay the same rows and verify the active release identity, prediction parity with A, and recovery time. A traffic shift alert alone warrants investigation.
5. **Kubernetes later.** Repeat this exact drill with a Deployment, Service, startup/readiness probes, resource requests and limits, and a rolling update. Introduce autoscaling after measuring sustainable capacity per replica. Store the model version in the deployment revision so reversing the rollout restores the model and image together.

Record the commit, model release, seed, input checksums, replica count, worker count, hardware, elapsed time, p95, error counts, and links to logs in each run report. Use a fixed-arrival-rate load generator for a sustained requests-per-second objective after the concurrency sweep.
