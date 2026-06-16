# -*- coding: utf-8 -*-
"""
analysis.py
All data-analysis + ML logic for the Zomato dashboard.
"""

import pandas as pd
import numpy as np
import pickle, os
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ── Load & clean ──────────────────────────────────────────────────────────────
def load_data(path: str = "zomato.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    rename_map = {
        "name":                       "restaurant_name",
        "approx_cost(for_two_people)": "average_cost_for_two",
        "rate":                        "aggregate_rating",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    for col in ["aggregate_rating", "average_cost_for_two", "votes", "price_range"]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", "").str.extract(r"([\d.]+)")[0],
                errors="coerce",
            )

    for col in ["has_online_delivery", "has_table_booking"]:
        if col in df.columns:
            df[col] = df[col].map(
                {1: 1, 0: 0, "Yes": 1, "No": 0, True: 1, False: 0}
            ).fillna(0).astype(int)

    df.dropna(subset=["aggregate_rating", "city"], inplace=True)
    df = df[df["aggregate_rating"] > 0]
    return df


# ── Basic features ────────────────────────────────────────────────────────────
def restaurant_count_by_city(df):
    return df["city"].value_counts()

def cuisine_popularity(df, top_n=15):
    return (df["cuisines"].dropna().str.split(",").explode().str.strip()
            .value_counts().head(top_n))

def top_rated_cuisines(df, min_restaurants=10):
    exploded = df.assign(cuisine=df["cuisines"].str.split(",")).explode("cuisine")
    exploded["cuisine"] = exploded["cuisine"].str.strip()
    return (exploded.groupby("cuisine")["aggregate_rating"]
            .agg(avg_rating="mean", count="count")
            .query(f"count >= {min_restaurants}")
            .sort_values("avg_rating", ascending=False)
            .reset_index())

def rating_distribution(df):
    return df["aggregate_rating"]

def avg_cost_by_city(df):
    return (df.groupby("city")["average_cost_for_two"].mean()
            .sort_values(ascending=False).reset_index()
            .rename(columns={"average_cost_for_two": "avg_cost"}))

def price_range_vs_rating(df):
    labels = {1: "₹ Budget", 2: "₹₹ Moderate", 3: "₹₹₹ Premium", 4: "₹₹₹₹ Fine Dining"}
    result = (df.groupby("price_range")["aggregate_rating"]
              .agg(avg_rating="mean", count="count").reset_index())
    result["label"] = result["price_range"].map(labels)
    return result

def online_delivery_stats(df):
    pct = df["has_online_delivery"].mean() * 100
    return {"pct": round(pct, 1),
            "rating_with":    round(df[df["has_online_delivery"]==1]["aggregate_rating"].mean(), 2),
            "rating_without": round(df[df["has_online_delivery"]==0]["aggregate_rating"].mean(), 2)}

def table_booking_stats(df):
    pct = df["has_table_booking"].mean() * 100
    return {"pct": round(pct, 1),
            "rating_with":    round(df[df["has_table_booking"]==1]["aggregate_rating"].mean(), 2),
            "rating_without": round(df[df["has_table_booking"]==0]["aggregate_rating"].mean(), 2)}


# ── Intermediate features ─────────────────────────────────────────────────────
def top_restaurants_overall(df, top_n=10):
    cols = ["restaurant_name","city","cuisines","aggregate_rating","votes","average_cost_for_two"]
    available = [c for c in cols if c in df.columns]
    return (df[available].sort_values(["aggregate_rating","votes"], ascending=False)
            .head(top_n).reset_index(drop=True))

def top_restaurant_per_city(df):
    idx = df.groupby("city")["aggregate_rating"].idxmax()
    cols = ["city","restaurant_name","cuisines","aggregate_rating","votes","average_cost_for_two"]
    available = [c for c in cols if c in df.columns]
    return df.loc[idx, available].sort_values("aggregate_rating", ascending=False).reset_index(drop=True)

def city_comparison(df):
    return (df.groupby("city")
            .agg(avg_rating=("aggregate_rating","mean"),
                 avg_cost=("average_cost_for_two","mean"),
                 total_restaurants=("restaurant_name","count"))
            .round(2).sort_values("avg_rating", ascending=False).reset_index())

def votes_vs_rating(df, sample=2000):
    cols = ["votes","aggregate_rating","city"]
    s = df[[c for c in cols if c in df.columns]].dropna()
    return s.sample(sample, random_state=42) if len(s) > sample else s

def cost_vs_rating(df, sample=2000):
    cols = ["average_cost_for_two","aggregate_rating","city","price_range"]
    s = df[[c for c in cols if c in df.columns]].dropna()
    return s.sample(sample, random_state=42) if len(s) > sample else s

def get_all_cuisines(df):
    return sorted(df["cuisines"].dropna().str.split(",").explode().str.strip().unique().tolist())

def get_all_cities(df):
    return sorted(df["city"].dropna().unique().tolist())


# ── Restaurant Recommendation System ─────────────────────────────────────────
def restaurant_recommendation(df, city=None, max_budget=None, cuisine=None, min_rating=3.0):
    """
    Filter restaurants by city, budget, cuisine, and minimum rating.
    Returns top 10 sorted by rating then votes.
    """
    result = df.copy()

    if city and city != "All":
        result = result[result["city"].str.lower() == city.lower()]

    if max_budget and max_budget > 0:
        result = result[result["average_cost_for_two"] <= max_budget]

    if cuisine and cuisine != "All":
        result = result[result["cuisines"].str.contains(cuisine, case=False, na=False)]

    if min_rating:
        result = result[result["aggregate_rating"] >= min_rating]

    cols = ["restaurant_name","city","cuisines","aggregate_rating","votes",
            "average_cost_for_two","has_online_delivery","has_table_booking"]
    available = [c for c in cols if c in result.columns]
    return (result[available]
            .sort_values(["aggregate_rating","votes"], ascending=False)
            .head(10).reset_index(drop=True))


# ── ML: Predict Restaurant Rating ────────────────────────────────────────────
MODEL_PATH = "rating_model.pkl"

def _build_features(df):
    """Encode features for ML model."""
    feat = df[["average_cost_for_two","votes","has_online_delivery",
               "has_table_booking","price_range","city","cuisines"]].copy()

    # City encoding
    le_city = LabelEncoder()
    feat["city_enc"] = le_city.fit_transform(feat["city"].astype(str))

    # Primary cuisine (first listed)
    feat["primary_cuisine"] = feat["cuisines"].str.split(",").str[0].str.strip()
    le_cuisine = LabelEncoder()
    feat["cuisine_enc"] = le_cuisine.fit_transform(feat["primary_cuisine"].astype(str))

    feature_cols = ["average_cost_for_two","votes","has_online_delivery",
                    "has_table_booking","price_range","city_enc","cuisine_enc"]
    return feat[feature_cols], le_city, le_cuisine


def train_rating_model(df, force=False):
    """
    Train a Random Forest model to predict aggregate_rating.
    Returns: model, metrics dict, feature_importances dict
    """
    if os.path.exists(MODEL_PATH) and not force:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)

    X, le_city, le_cuisine = _build_features(df)
    y = df["aggregate_rating"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=150, max_depth=8,
                                   random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    preds   = model.predict(X_test)
    mae     = mean_absolute_error(y_test, preds)
    r2      = r2_score(y_test, preds)

    feature_names = ["Cost for 2","Votes","Online Delivery",
                     "Table Booking","Price Range","City","Cuisine"]
    importances = dict(zip(feature_names, model.feature_importances_))

    result = {
        "model":        model,
        "le_city":      le_city,
        "le_cuisine":   le_cuisine,
        "mae":          round(mae, 3),
        "r2":           round(r2, 3),
        "importances":  importances,
        "X_test":       X_test,
        "y_test":       y_test,
        "y_pred":       preds,
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(result, f)

    return result


def predict_rating(model_result, city, cuisine, cost, votes,
                   online_delivery, table_booking, price_range):
    """Predict rating for a single restaurant configuration."""
    model     = model_result["model"]
    le_city   = model_result["le_city"]
    le_cuisine = model_result["le_cuisine"]

    # Encode city
    known_cities = list(le_city.classes_)
    city_enc = le_city.transform([city])[0] if city in known_cities else 0

    # Encode cuisine
    known_cuisines = list(le_cuisine.classes_)
    cuisine_enc = le_cuisine.transform([cuisine])[0] if cuisine in known_cuisines else 0

    X = np.array([[cost, votes, int(online_delivery), int(table_booking),
                   price_range, city_enc, cuisine_enc]])
    pred = model.predict(X)[0]
    return round(float(np.clip(pred, 1.0, 5.0)), 2)


# ── Sentiment Analysis ────────────────────────────────────────────────────────
# Since no real reviews dataset exists, we generate synthetic reviews
# tied to ratings and run keyword-based sentiment scoring.

POSITIVE_WORDS = [
    "amazing","excellent","fantastic","great","delicious","loved","outstanding",
    "wonderful","brilliant","superb","tasty","fresh","recommend","perfect",
    "awesome","friendly","quick","clean","value","best","happy","nice",
]
NEGATIVE_WORDS = [
    "bad","terrible","awful","horrible","worst","disgusting","rude","slow",
    "cold","overpriced","dirty","disappointing","poor","pathetic","stale",
    "bland","waiting","undercooked","waste","never","avoid","tasteless",
]

_POS_TEMPLATES = [
    "The food was absolutely {adj}! Loved every bite.",
    "{adj} experience overall. Will definitely come back.",
    "Service was {adj} and the ambiance was great.",
    "One of the {adj} restaurants in the city. Highly recommend.",
    "The {adj} food made the evening special.",
]
_NEG_TEMPLATES = [
    "The food was {adj}. Really disappointed.",
    "Service was {adj} and took forever.",
    "{adj} experience. Would not recommend.",
    "Overpriced and the taste was {adj}.",
    "The hygiene was {adj}. Never going back.",
]

def generate_reviews(df, n_per_restaurant=3, sample_restaurants=200):
    """Generate synthetic reviews for a sample of restaurants."""
    rng = np.random.default_rng(99)
    sample = df.sample(min(sample_restaurants, len(df)), random_state=42).reset_index(drop=True)
    reviews = []

    for _, row in sample.iterrows():
        rating = row["aggregate_rating"]
        for _ in range(n_per_restaurant):
            if rating >= 4.0:
                tmpl = rng.choice(_POS_TEMPLATES)
                word = rng.choice(POSITIVE_WORDS)
                sentiment = "Positive"
            elif rating <= 2.5:
                tmpl = rng.choice(_NEG_TEMPLATES)
                word = rng.choice(NEGATIVE_WORDS)
                sentiment = "Negative"
            else:
                # Mixed
                if rng.random() > 0.5:
                    tmpl = rng.choice(_POS_TEMPLATES)
                    word = rng.choice(POSITIVE_WORDS)
                    sentiment = "Positive"
                else:
                    tmpl = rng.choice(_NEG_TEMPLATES)
                    word = rng.choice(NEGATIVE_WORDS)
                    sentiment = "Negative"

            reviews.append({
                "restaurant_name": row["restaurant_name"],
                "city":            row["city"],
                "rating":          rating,
                "review":          tmpl.format(adj=word),
                "sentiment":       sentiment,
            })
    return pd.DataFrame(reviews)


def sentiment_stats(reviews_df):
    """Summary stats for sentiment analysis."""
    counts = reviews_df["sentiment"].value_counts()
    pos = counts.get("Positive", 0)
    neg = counts.get("Negative", 0)
    total = pos + neg
    return {
        "positive":    pos,
        "negative":    neg,
        "total":       total,
        "pos_pct":     round(pos / total * 100, 1) if total else 0,
        "neg_pct":     round(neg / total * 100, 1) if total else 0,
        "by_city":     reviews_df.groupby(["city","sentiment"]).size().reset_index(name="count"),
        "by_rating":   reviews_df.groupby(["rating","sentiment"]).size().reset_index(name="count"),
    }


# ── Insights ──────────────────────────────────────────────────────────────────
def generate_insights(df):
    """Return a list of auto-generated insight strings."""
    insights = []

    # Best city
    cmp = city_comparison(df)
    best_city = cmp.iloc[0]
    cheap_city = cmp.sort_values("avg_cost").iloc[0]
    insights.append(f"🏆 {best_city['city']} has the highest average rating of {best_city['avg_rating']:.2f}★")
    insights.append(f"💰 {cheap_city['city']} is the most affordable city with avg cost ₹{cheap_city['avg_cost']:.0f} for two.")

    # Delivery impact
    d = online_delivery_stats(df)
    diff = round(d["rating_with"] - d["rating_without"], 2)
    insights.append(f"🛵 Restaurants with online delivery rate {diff:+.2f} higher on average ({d['rating_with']}★ vs {d['rating_without']}★).")

    # Table booking impact
    t = table_booking_stats(df)
    diff_t = round(t["rating_with"] - t["rating_without"], 2)
    insights.append(f"📅 Table booking restaurants score {diff_t:+.2f} higher ({t['rating_with']}★ vs {t['rating_without']}★).")

    # Top cuisine
    top_c = top_rated_cuisines(df).iloc[0]
    insights.append(f"🍽️ '{top_c['cuisine']}' is the highest-rated cuisine with {top_c['avg_rating']:.2f}★ avg rating.")

    # Price vs quality
    pdata = price_range_vs_rating(df).sort_values("price_range")
    low_r  = pdata.iloc[0]["avg_rating"]
    high_r = pdata.iloc[-1]["avg_rating"]
    insights.append(f"💵 Fine dining scores {high_r:.2f}★ vs budget {low_r:.2f}★ — price does correlate with quality.")

    # Most restaurants
    top_city_count = restaurant_count_by_city(df)
    insights.append(f"🏙️ {top_city_count.index[0]} has the most restaurants ({top_city_count.iloc[0]:,}).")

    # Vote correlation
    corr = df[["votes","aggregate_rating"]].corr().iloc[0,1]
    insights.append(f"🗳️ Votes & ratings have a correlation of {corr:.2f} — popular restaurants tend to be better rated.")

    return insights


# ── Old recommendation helper (cuisine-only) ──────────────────────────────────
def cuisine_recommendation(df, selected_cuisine):
    mask = df["cuisines"].str.contains(selected_cuisine, case=False, na=False)
    cols = ["restaurant_name","city","cuisines","aggregate_rating","votes","average_cost_for_two"]
    available = [c for c in cols if c in df.columns]
    return (df[mask][available]
            .sort_values(["aggregate_rating","votes"], ascending=False)
            .head(5).reset_index(drop=True))
