# 🍽️ Zomato Restaurant Analysis Dashboard

An end-to-end data analysis project built with **Python · Pandas · Plotly Dash**.

---

## 📁 Project Structure

```
zomato/
├── generate_data.py    # Generates a realistic zomato.csv dataset
├── analysis.py         # All analysis logic (pure functions returning DataFrames)
├── app.py              # Interactive Dash dashboard
├── export_charts.py    # Exports all charts as PNG to ./charts/
├── requirements.txt    # Python dependencies
└── charts/             # Auto-created PNG exports
```

---

## 🚀 Quick Start

### 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### 2 — Generate the dataset
```bash
python generate_data.py
```
> Skip this step if you already have a `zomato.csv` file (e.g., from Kaggle).
> The file must contain these columns: `city`, `cuisines`, `aggregate_rating`,
> `average_cost_for_two`, `price_range`, `has_online_delivery`, `has_table_booking`, `votes`.

### 3 — Launch the dashboard
```bash
python app.py
```
Open **http://127.0.0.1:8050** in your browser.

### 4 — Export static charts (optional)
```bash
python export_charts.py
```
Charts are saved to `./charts/` as PNG files.

---

## 📊 Features

### Basic Analysis
| Feature | Visualisation |
|---|---|
| Restaurant Count by City | Bar chart |
| Most Popular Cuisines | Horizontal bar |
| Top-Rated Cuisines | Horizontal bar with avg rating |
| Rating Distribution | Histogram with mean line |
| Average Cost for Two by City | Bar chart |
| Price Range vs Rating | Bar chart |
| Online Delivery Analysis | Donut + comparison bar |
| Table Booking Impact | Bar + donut |

### Intermediate Analysis
| Feature | Visualisation |
|---|---|
| Top 10 Restaurants Overall | Sortable data table |
| Best Restaurant per City | Sortable data table |
| City-wise Comparison | Bubble scatter (cost vs rating) |
| Votes vs Rating | Scatter with LOWESS trend |
| Cost vs Rating | Scatter with LOWESS trend |

### Cuisine Recommender
- Select any cuisine from a dropdown
- Returns top 5 highest-rated restaurants for that cuisine

---

## 🗂️ Using Your Own Data (Kaggle Zomato Dataset)

Download the dataset from Kaggle:  
https://www.kaggle.com/datasets/shrutimehta/zomato-restaurants-data

Place `zomato.csv` in the project root. The `analysis.py` loader handles common
Kaggle column name variants automatically.

---

## 🛠️ Tech Stack

- **Pandas / NumPy** – data wrangling & analysis
- **Plotly / Dash** – interactive charts & dashboard
- **Dash Bootstrap Components** – responsive layout
- **Matplotlib / Seaborn** – static chart exports
- **scikit-learn** – (available for future ML features)
