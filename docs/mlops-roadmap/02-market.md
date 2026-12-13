# 2. Match the work to MLOps jobs

[Start](01-project-corrections.md) · [Next — high-level design](03-high-level-design.md)

These employer descriptions were reviewed on 23 November 2026. Germany was the geographic focus. Each row connects one employer requirement to an artifact a reviewer could inspect. Postings and application status can change.

| Role and location | Hiring signal | Evidence to build |
|---|---|---|
| Seedtag, MLops Engineer, remote contracts available in Germany | 2–4 years operating production ML. Python APIs, dashboards, drift detection, alerting, and cost optimization. | Benchmark, drift report, alert drill, and cost per 1,000 predictions. [Posting](https://jobs.seedtag.com/jobs/8563759-mlops-engineer) |
| SIMCON, ML Engineer – MLOps & Platform Engineering, Germany remote or Würselen hybrid | Traceable data and repeatable releases. Tracking tools, AWS, and Terraform appear among desirable skills. | Reproduce a model from a snapshot and deploy its immutable release. [Posting](https://simcon.jobs.personio.de/job/2701942) |
| OMMAX, AI Platform / MLOps Engineer, Munich hybrid | 3–6 years in platform, infrastructure, or cloud engineering. Docker, Kubernetes, Terraform, networking, and security. | Infrastructure plan, role permissions, readiness checks, rollback evidence. [Posting](https://ommax.jobs.personio.de/job/2579359?language=en) |
| Smartly, Senior Machine Learning Engineer, AI Platform, Berlin hybrid | Production software, ML services under a service-level agreement, evaluation, diagnostics, and scalable pipelines. | Load profile, service objective, and incident report. [Posting](https://job-boards.greenhouse.io/smartlyio/jobs/6020669004) |
| Aroundhome, Senior Data Scientist/ML Ops Engineer, Berlin hybrid or remote within Germany or Portugal | Advanced SQL, calibration, experimental design, and measurable customer outcomes. | SQL batch ranking, calibration plot, and a controlled outreach experiment design. [Posting](https://aroundhome.jobs.personio.de/job/2869515) |
| Zalando, Machine Learning Engineer, Berlin | Production feature pipelines, Flink and Spark, orchestration, CI/CD, and distributed monitoring. | For streaming-oriented applications, extend the batch pipeline with replayable events and measure freshness. [Posting](https://jobs.zalando.com/en/jobs/2725723) |

Additional role descriptions informed the design. Application availability for these roles remained unverified.

- SumUp emphasizes training and serving tools used across teams. Demonstrate that a second engineer can release a candidate using documented inputs. [SumUp](https://www.sumup.com/careers/positions/berlin-germany/data-engineerscientist/senior-machine-learning-engineer-platform-team/8712443002/)
- SIXT emphasizes self-service deployment, observability, and infrastructure cost across classical ML and generative AI. [SIXT](https://www.sixt.jobs/it/jobs/c92e7395-a4d4-4122-9338-79dc18dd205e)
- DKB emphasizes shared AWS infrastructure, CI/CD, centralized logging, and monitoring. The posting asks for C1 German and English. [DKB](https://jobs.dkb.de/job/MLOps-Engineer/21985-de_DE/)
- Capgemini emphasizes isolated deployments and automated Python pipelines. An offline test with local artifacts demonstrates a relevant part of that work. [Capgemini](https://careers.capgemini.com/job/Berlin-Senior-MLOps-Engineer-Public-Sector-%28wmd%29/1412443733/)

## Preparing for future roles

Future demand is uncertain. Invest first in skills that transfer across platforms: evaluation design, data lineage, versioned interfaces, capacity measurement, incident diagnosis, and recovery. Keep the prediction contract and release manifest independent of the model family. Choose follow-on work by target role: Terraform and Kubernetes for platform engineering, SQL and calibrated ranking for applied ML, or event replay for streaming roles. Revisit postings when choosing that extension and record the requirement it supports.
