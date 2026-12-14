# Yuva Intern Week 2 – Logistics Data Preprocessing

## Project title
**Inventory and Sales Data Preprocessing Using Python**

## Overview
This project demonstrates a preprocessing pipeline for a logistics inventory scenario:
- Create a small synthetic logistics dataset.
- Inspect columns, data types and summary statistics.
- Convert date and numeric columns.
- Remove exact duplicate rows.
- Handle missing numerical values using the median.
- Flag possible shipping-cost outliers using the IQR method.
- Normalize selected numerical columns with Min-Max scaling.
- Export the prepared data to `cleaned_logistics_data.csv`.

## Important data note
The included records are **synthetic sample data** created for learning. They are not real company records or a downloaded public dataset. Replace them with an approved public or company dataset if your task requires real data, and record the source and licence.

## Install
```bash
pip install -r requirements.txt
```

## Run
```bash
python logistics_data_preprocessing.py
```

The script creates `cleaned_logistics_data.csv` in the current working folder.

## Files
- `logistics_data_preprocessing.py` – preprocessing code.
- `requirements.txt` – required Python packages.
- `README.md` – project instructions.

## Method notes
- Median imputation is a simple demonstration choice. Review why data is missing before using it in a real project.
- IQR identifies possible outliers; it does not prove a record is wrong. The code flags but does not automatically delete outliers.
- Min-Max scaling is fitted on this demonstration dataset. For machine-learning evaluation, fit the scaler on training data only and transform test data with that fitted scaler.
