# Amazon Review Intelligence System

Customer-facing Streamlit prototype for analysing Amazon product reviews.

## Main functions
- Analyse one customer review and star rating
- Generate a customer concern score
- Detect likely issue theme and risk level
- Upload new review CSV files
- Create a customer issue queue
- Generate a weekly customer insight summary

## Required CSV columns
- `reviews.text`
- `reviews.rating`

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
