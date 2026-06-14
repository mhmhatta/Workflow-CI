# Workflow CI

Repository ini berisi Kriteria 3: MLflow Project, workflow CI, artifact upload, dan Docker image build untuk model Credit Card Fraud Detection.

## Struktur

```text
Workflow-CI
├── .workflow/
├── .github/workflows/train.yml
└── MLProject/
    ├── modelling.py
    ├── conda.yaml
    ├── MLProject
    ├── namadataset_preprocessing/
    ├── Tautan ke Docker Hub.txt
    ├── preprocess.py
    └── requirements.txt
```

## Run Lokal

```bash
cd MLProject
pip install -r requirements.txt
mlflow run . -e train --env-manager=local
```

## GitHub Actions

Workflow akan:

1. Menyiapkan Python dan dependency.
2. Download dataset dari Kaggle jika dataset siap latih belum tersedia.
3. Menjalankan preprocessing bila `train.csv` dan `test.csv` belum ada.
4. Menjalankan training melalui MLflow Project.
5. Upload artefak model ke GitHub Actions artifact.
6. Build Docker image dengan `mlflow models build-docker`.
7. Push Docker image ke Docker Hub.

Secrets yang dibutuhkan:

- `KAGGLE_USERNAME`
- `KAGGLE_KEY`
- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`
