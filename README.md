Стартовий MLOps-проєкт для прогнозування відтоку клієнтів (Customer Churn) телеком-компанії.
Задача — бінарна класифікація: передбачити, чи піде клієнт (`Churn = Yes/No`).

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