# 1. Correct the vehicle insurance pipeline

Start here. The portfolio goal is to show how an engineer takes a customer-response model from a reproducible experiment to a service they can operate. Follow the five documents in order.

1. **Current project corrections** (this document)
2. [Job requirements and portfolio evidence](02-market.md)
3. [High-level system design](03-high-level-design.md)
4. [Low-level design and implementation sequence](04-low-level-design.md)
5. [Operations, verification, and release checklist](05-operations.md)

> Status, December 2026: most code items below are now done. The text describes the
> earlier code. Current results are in the [README](../../README.md).

## Current baseline

The notebooks explore the insurance dataset and populate MongoDB. The six-stage Python pipeline ingests records, validates columns, transforms features, trains a Random Forest, evaluates it against an S3 incumbent, and uploads accepted candidates. FastAPI serves predictions through an HTML form. GitHub Actions builds a Docker image in ECR and replaces the container on EC2. Request logging already records route, duration, status, and request ID. Full live deployment and end-to-end telemetry remain unverified. [Pipeline](../../src/pipline/training_pipeline.py) · [API](../../app.py) · [Request logger](../../src/request_logging.py)

## Correction backlog in dependency order

| Priority | Observed issue | Change and acceptance check |
|---|---|---|
| 1 | SMOTEENN changes the test population. The trainer gates on training accuracy. | Use a versioned, stratified split with a fixed seed. Check for duplicate customer IDs before splitting. Fit encoders, scalers, and resampling on training data only. Tune on validation and reserve a final holdout. Assert holdout IDs, counts, and labels survive transformation. [Transformation](../../src/components/data_transformation.py) · [Trainer](../../src/components/model_trainer.py) |
| 2 | Candidate F1 and incumbent F1 use different populations. An incumbent prediction failure can trigger first-deployment behavior. The configured improvement margin is unused. | Score both serialized models on identical validation rows. Enforce the configured margin, define first-release minimum quality, and block promotion on comparison errors. Test all three outcomes. [Evaluation](../../src/components/model_evaluation.py) |
| 3 | Validation mainly checks column counts and presence. Training and evaluation separately encode categories. The form expects pre-encoded columns. | Validate types, ranges, categories, missing values, and target domain. Package raw-feature transformations with the model. Verify the same example scores identically through batch inference and HTTP, including after serialization. [Validation](../../src/components/data_validation.py) · [Estimator](../../src/entity/estimator.py) |
| 4 | Artifact paths use an import-time timestamp. Mongo ingestion materializes the whole collection in memory. | Allocate one unique run ID per invocation. Record a dataset checksum and row count. Stream larger exports in batches into an immutable snapshot. Verify two overlapping jobs have disjoint paths and a retry reuses the intended snapshot. [Configuration](../../src/entity/config_entity.py) · [Mongo reader](../../src/data_access/proj1_data.py) |
| 5 | The serving path reloads the estimator per request. A public GET runs training synchronously. | Move training to a separately authorized job. Warm one pinned model per worker and admit traffic after a smoke prediction. Verify a training run leaves the serving latency budget intact. [Prediction](../../src/pipline/prediction_pipeline.py) |
| 6 | Two push workflows deploy a mutable latest tag. S3 lookup uses prefixes. | Consolidate workflows, test on pull requests, deploy by image digest and exact model version, and demonstrate rollback. Use short-lived deployment credentials and runtime roles. Exclude local secrets and Git metadata from the Docker context. [First workflow](../../.github/workflows/aws.yaml) · [Second workflow](../../.github/workflows/awes.yaml) · [Storage](../../src/cloud_storage/aws_storage.py) |

## Evidence before updating the README

The bundled CSV has 381,109 rows and 46,710 positive responses (12.3%). The README reports 762,218 training records and 91.8% F1. Reconcile counts by recording raw rows, unique IDs, split sizes, and post-resampling training size. Recompute the score on the natural distribution. Publish average precision, confusion matrix, and precision and lift for the top 10% of customers ranked by score. Compare against random outreach and a simple logistic regression baseline. Label the result as an offline estimate. [Current performance claims](../../README.md)
