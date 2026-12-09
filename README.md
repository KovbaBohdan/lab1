Стартовий MLOps-проєкт для прогнозування відтоку клієнтів (Customer Churn) телеком-компанії.
Задача — бінарна класифікація: передбачити, чи піде клієнт (`Churn = Yes/No`).
Мета проєкту — побудувати відтворюваний базовий (baseline) ML-процес: від сирих даних до навченої моделі та збережених метрик.

## Дані

Використано відкритий набір даних **Telco Customer Churn**:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Файл даних уже лежить у репозиторії: `data/raw/churn.csv`.


## Структура проєкту

```
customer-churn-mlops/
├── data/
│   ├── raw/              # початкові дані (churn.csv)
│   └── processed/        # підготовлені дані
├── models/               # збережені моделі (не комітяться в Git)
├── notebooks/            # експерименти та аналіз
├── reports/              # метрики та звіти
├── src/
│   ├── __init__.py
│   ├── data_preparation.py   # завантаження та підготовка даних
│   └── train.py              # навчання базової моделі
├── tests/                # тести
├── README.md
├── requirements.txt
└── .gitignore
```

## Встановлення

Потрібні Python 3.10+ та Git.

```bash
git clone https://github.com/KovbaBohdan/lab1.git
cd lab1
python -m venv .venv
```

Активація віртуального середовища:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Встановлення залежностей:

```bash
pip install -r requirements.txt
```

> Примітка: код підготовки даних сумісний лише з pandas 2.x, тому в `requirements.txt` зафіксовано `pandas<3`.

## Запуск навчання

Запускати з кореневої папки проєкту:

```bash
python src/train.py
```

Скрипт:
1. завантажує та готує дані (`src/data_preparation.py`);
2. ділить їх на навчальну (80%) і тестову (20%) вибірки (`random_state=42`);
3. навчає базову модель — `StandardScaler` + `LogisticRegression` (Pipeline);
4. зберігає модель у `models/baseline_model.joblib`;
5. зберігає метрики у `reports/baseline_metrics.json` і виводить їх у термінал.

Файл моделі не зберігається в Git (вказаний у `.gitignore`) — він створюється локально після запуску навчання.

## Результати

Метрики базової моделі на тестовій вибірці:

| Метрика   | Значення |
|-----------|----------|
| Accuracy  | 0.764    |
| Precision | 0.730    |
| Recall    | 0.174    |
| F1-score  | 0.281    |
| ROC-AUC   | 0.819    |

## Висновок

Створено відтворюваний базовий ML-процес для задачі Customer Churn.
Модель добре ранжує клієнтів за ризиком відтоку (ROC-AUC ≈ 0.82), але виявляє лише невелику частку клієнтів, які пішли (recall ≈ 0.17).
Через дисбаланс класів accuracy не є показовою метрикою.
Напрями покращення: видалити `customerID` з ознак, перетворити `TotalCharges` на число, врахувати дисбаланс класів (`class_weight="balanced"`) та підібрати поріг класифікації.