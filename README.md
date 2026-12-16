Стартовий MLOps-проєкт для прогнозування відтоку клієнтів (Customer Churn) телеком-компанії.
Задача: передбачити, чи піде клієнт (`Churn = Yes/No`).

Набір даних знаходиться за посиланням:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

а також лежить у папці: `data/raw/churn.csv`.


## Структура проєкту

data/raw — початкові дані без змін;
data/processed — підготовлені дані;
src — основний код;
models — збережені ML-моделі;
reports — метрики, графіки, короткі звіти;
notebooks — експерименти та первинний аналіз;
tests — прості перевірки коду або структури.



```bash
git clone https://github.com/KovbaBohdan/lab1.git
cd lab1
python -m venv .venv
```

Активація віртуального середовища:

```bash
.venv\Scripts\Activate.ps1
```

Встановлення залежностей:

```bash
pip install -r requirements.txt
```

## Запуск навчання

Запускати з кореневої папки проєкту:

```bash
python src/train.py
```


### 1. Валідація даних

```bash
python src/validate_data.py
```
Звіт зберігається у `reports/data_validation_report.json`.

- `passed` — дані коректні, можна навчати модель;
- `failed` — знайдено помилки, скрипт завершується з кодом 1, навчання запускати не слід.

### 2. Версіонування даних

```bash
python src/version_data.py
```

Створює версію `data/processed/churn_v1.csv` (числова `TotalCharges`, без дублікатів) та метадані `churn_v1_metadata.json` з контрольними сумами SHA-256.

### 3. MLflow UI

```bash
mlflow ui --host 127.0.0.1 --port 5000
```
http://127.0.0.1:5000.

### 4. Навчання моделі

```bash
python src/train.py --model-type logistic_regression
python src/train.py --model-type random_forest
```


## Результати

| Модель | accuracy | precision | recall | f1 | roc_auc |
|--------|----------|-----------|--------|----|---------|
| Logistic Regression | 0.795 | 0.624 | **0.572** | **0.597** | **0.836** |
| Random Forest | **0.801** | **0.677** | 0.476 | 0.559 | 0.833 |

Основна метрика — **recall**, оскільки важливо знайти якомога більше клієнтів з ризиком відтоку.
Обрано **Logistic Regression** (`CustomerChurnClassifier`, версія 2). Обґрунтування — у `reports/model_selection.md`.

## CI/CD

![MLOps CI](https://github.com/KovbaBohdan/lab1/actions/workflows/mlops-ci.yml/badge.svg)

Проєкт використовує GitHub Actions workflow `MLOps CI` (`.github/workflows/mlops-ci.yml`).
Він запускається після кожного push або pull request у гілку `main`.

Pipeline виконує:
- встановлення залежностей;
- перевірку Python-коду (`compileall`);
- тести (`pytest`);
- валідацію даних;
- створення версії датасету;
- smoke training;
- Docker build.

Локально ті самі перевірки:
python -m compileall src app tests
pytest -q
python src/validate_data.py
python src/version_data.py
python src/train.py
docker build -t churn-api-local:latest .

Опис можливих наступних CD-кроків — у `reports/cicd_notes.md`.