# MLOps Capstone Project — IMDB Sentiment Analysis

An end-to-end MLOps pipeline that trains a sentiment analysis model on IMDB movie reviews and serves it through a Flask web app, with full experiment tracking, data/model versioning, CI/CD, containerization, Kubernetes deployment on AWS EKS, and Prometheus monitoring.

## Overview

This project takes a text classification model (positive/negative sentiment on movie reviews) from raw data all the way to a monitored production deployment. It follows the [cookiecutter data science](https://drivendata.github.io/cookiecutter-data-science/) project layout and wires together the following stack:

| Concern | Tool |
|---|---|
| Data & pipeline versioning | [DVC](https://dvc.org/) (with S3 remote storage) |
| Experiment tracking & model registry | [MLflow](https://mlflow.org/) (hosted on [DagsHub](https://dagshub.com/)) |
| Model serving | Flask + Gunicorn |
| Containerization | Docker |
| Container registry | AWS ECR |
| Orchestration | Kubernetes on AWS EKS |
| CI/CD | GitHub Actions |
| Monitoring | Prometheus (via `prometheus_client`) |

## Architecture / Pipeline

The ML pipeline is defined as a DVC DAG (`dvc.yaml`) with the following stages, run end-to-end via `dvc repro`:

1. **`data_ingestion`** — pulls the raw IMDB reviews dataset, splits into train/test (`data_ingestion.test_size` in `params.yaml`), can read from an S3-backed data source.
2. **`data_preprocessing`** — cleans text (lowercasing, stopword removal, punctuation/number/URL stripping, lemmatization).
3. **`feature_engineering`** — vectorizes text using Bag-of-Words / TF-IDF (`feature_engineering.max_features` in `params.yaml`), saving the fitted vectorizer to `models/vectorizer.pkl`.
4. **`model_building`** — trains a classifier and saves it to `models/model.pkl`.
5. **`model_evaluation`** — evaluates the model, logs metrics (`reports/metrics.json`) and experiment metadata (`reports/experiment_info.json`) to MLflow.
6. **`model_registration`** — registers the model in the MLflow Model Registry.

A separate script, `scripts/promote_model.py`, promotes a newly trained model from `Staging` to `Production`/`Staging` once it passes tests.

At inference time, `flask_app/app.py`:
- Fetches the latest registered model version from the MLflow registry (via DagsHub).
- Loads the corresponding fitted vectorizer from `models/vectorizer.pkl`.
- Applies the same text-normalization pipeline used during training.
- Serves predictions through a simple web form (`/predict`) and exposes custom Prometheus metrics at `/metrics` (request counts, latency, prediction counts).

## Project Structure

```
├── src/
│   ├── data/              # data ingestion & preprocessing
│   ├── features/          # feature engineering (vectorization)
│   ├── model/              # training, evaluation, registration, prediction
│   ├── connections/        # S3 connection helper
│   ├── visualization/      # plotting utilities
│   └── logger/              # shared logging setup
├── flask_app/
│   ├── app.py               # Flask inference service
│   ├── preprocessing_utility.py
│   ├── templates/index.html
│   └── requirements.txt
├── scripts/
│   └── promote_model.py     # promotes best model in MLflow registry
├── notebooks/                # exploratory notebooks (BoW vs TF-IDF, hyperparameter search)
├── tests/
│   ├── test_model.py         # model-level tests (used in CI)
│   └── test_flask_app.py     # Flask app tests (used in CI)
├── models/                   # vectorizer.pkl, model.pkl (DVC-tracked outputs)
├── reports/                  # metrics.json, experiment_info.json, figures
├── dvc.yaml / dvc.lock        # DVC pipeline definition
├── params.yaml                 # pipeline hyperparameters
├── Dockerfile                    # builds the Flask serving image
├── deployment.yaml                 # Kubernetes Deployment + LoadBalancer Service
├── .github/workflows/ci.yaml         # CI/CD pipeline
├── requirements.txt                    # full pipeline/dev dependencies
└── setup.py                              # makes `src` pip-installable
```

## Getting Started

### Prerequisites

- Python 3.10
- [DVC](https://dvc.org/) with S3 remote configured
- Docker
- AWS CLI configured with credentials for ECR/EKS
- `kubectl` and `eksctl` (for Kubernetes deployment)
- A [DagsHub](https://dagshub.com/) account for MLflow tracking (or your own MLflow server)

### 1. Clone and install

```bash
git clone https://github.com/Lucifero-debug/mlops-capstone-project.git
cd mlops-capstone-project

python -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure environment variables

The app and pipeline authenticate to MLflow/DagsHub using a token stored in an environment variable:

```bash
export CAPSTONE_TEST=<your-dagshub-token>
```

### 3. Reproduce the pipeline

```bash
dvc repro
```

This runs data ingestion → preprocessing → feature engineering → model building → evaluation → registration, logging each run to MLflow on DagsHub.

### 4. Run the Flask app locally

```bash
cd flask_app
pip install -r requirements.txt
python app.py
```

The app will be available at `http://localhost:5000`. Prometheus-compatible metrics are exposed at `http://localhost:5000/metrics`.

### 5. Run tests

```bash
python -m unittest tests/test_model.py
python -m unittest tests/test_flask_app.py
```

## Docker

Build and run the serving image locally:

```bash
docker build -t flask-app .
docker run -p 5000:5000 -e CAPSTONE_TEST=<your-dagshub-token> flask-app
```

The `Dockerfile` uses `python:3.10-slim`, copies the Flask app and the fitted vectorizer, installs dependencies, downloads required NLTK corpora (`stopwords`, `wordnet`), and serves via **Gunicorn** on port `5000`.

## CI/CD

`.github/workflows/ci.yaml` runs on every push and performs the full pipeline-to-production flow:

1. Checkout code, set up Python 3.10, cache pip dependencies.
2. Install dependencies and run `dvc repro` to reproduce the full ML pipeline.
3. Run model tests (`tests/test_model.py`).
4. Promote the newly trained model in the MLflow registry (`scripts/promote_model.py`).
5. Run Flask app tests (`tests/test_flask_app.py`).
6. Authenticate to AWS ECR, build the Docker image, tag it, and push it.
7. Update kubeconfig for the target EKS cluster (`flask-app-cluster` in `eu-north-1`).
8. Create/update a Kubernetes Secret (`capstone-secret`) holding the DagsHub token.
9. Apply `deployment.yaml` to roll out the new image to EKS.

**Required GitHub Secrets:**

| Secret | Purpose |
|---|---|
| `CAPSTONE_TEST` | DagsHub/MLflow auth token |
| `AWS_ACCESS_KEY_ID` | AWS credentials for ECR/EKS |
| `AWS_SECRET_ACCESS_KEY` | AWS credentials for ECR/EKS |
| `AWS_REGION` | AWS region (`eu-north-1`) |
| `AWS_ACCOUNT_ID` | AWS account ID |
| `ECR_REPOSITORY` | ECR repository name |

## Kubernetes Deployment

`deployment.yaml` defines:
- A **Deployment** (`flask-app`) with 2 replicas, pulling the image from ECR, requesting 256Mi/250m and capped at 512Mi/1 CPU, with the DagsHub token injected from a Kubernetes Secret (`capstone-secret`).
- A **LoadBalancer Service** (`flask-app-service`) exposing port `5000`.

To deploy manually:

```bash
aws eks update-kubeconfig --region eu-north-1 --name flask-app-cluster

kubectl create secret generic capstone-secret \
  --from-literal=CAPSTONE_TEST=<your-dagshub-token>

kubectl apply -f deployment.yaml
kubectl get svc flask-app-service   # get the external LoadBalancer URL
```

## Monitoring

The Flask app exposes custom Prometheus metrics at `/metrics`:
- `app_request_count` — total requests, labeled by method and endpoint.
- `app_request_latency_seconds` — request latency histogram, labeled by endpoint.
- `model_prediction_count` — count of predictions per predicted class.

Point a Prometheus server at the app's LoadBalancer address (host:port only, no scheme) to scrape these, and layer Grafana on top for dashboards.

## License

See [LICENSE](./LICENSE).

---
*Built on the [cookiecutter data science](https://drivendata.github.io/cookiecutter-data-science/) template.*