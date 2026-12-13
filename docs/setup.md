# Setup: the cloud-backed pipeline

For running without any cloud account, see [the README](../README.md#try-it-no-cloud-account-needed).

## Environment variables

Create a `.env` file in the repository root (never commit it):

```bash
MONGODB_URL="mongodb+srv://<user>:<password>@<cluster>/?retryWrites=true&w=majority"
AWS_ACCESS_KEY_ID="..."
AWS_SECRET_ACCESS_KEY="..."
AWS_DEFAULT_REGION="us-east-1"
```

## Data and training

1. Upload `notebook/data.csv` to MongoDB with the notebooks in `notebook/`.
2. Train, evaluate and push the model to S3:

```bash
python -m src.pipeline.training_pipeline
python app.py
```

## Docker

```bash
docker build -t vehicle-insurance-mlops .
docker run --env-file .env -p 5000:5000 vehicle-insurance-mlops
```

## Deployment to AWS

1. Create an ECR repository, an S3 bucket named `vehicle-insurance-model-registry` and an IAM
   user with access to them. Bucket names are global: if that one is taken, pick another and set
   `MODEL_BUCKET_NAME` for training and for the container (`-e MODEL_BUCKET_NAME=...` in
   `.github/workflows/aws.yaml`).
2. Create an EC2 instance, install Docker, register it as a self-hosted GitHub Actions
   runner and open port 5000.
3. Add the repository secrets `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`,
   `AWS_DEFAULT_REGION`, `ECR_REPO` and `MONGODB_URL`.
4. Train once, so a model is in S3 before the first deploy.
5. Actions tab, **Deploy to EC2**, **Run workflow**.

The workflow runs the tests, pushes an image tagged with the commit, replaces the
container and returns to the previous image if `/ready` fails.

## Checks

```bash
pip install -r requirements-dev.txt
python -m unittest discover tests
python test_utilities/test_aws_connection.py
```
