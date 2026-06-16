"""
generate_data.py
Generates a realistic Zomato-style dataset and saves it as zomato.csv
Run this once before launching the dashboard.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# ── Real-sounding restaurant names ───────────────────────────────────────────
PREFIXES = [
    "Spice", "Royal", "Golden", "Saffron", "Blue", "Urban", "The", "Desi",
    "Masala", "Tandoor", "Green", "Silver", "Grand", "Classic", "Little",
    "Bombay", "Delhi", "Chennai", "Mughal", "Punjab", "Bengal", "Kerala",
    "Hyderabadi", "Rajasthani", "Coastal", "Skyline", "Garden", "Heritage",
    "Flavor", "Zest", "Spicy", "Crispy", "Fresh", "Gourmet", "Fusion",
    "Authentic", "Modern", "Street", "Crave", "Bites",
]

SUFFIXES = [
    "Kitchen", "Dhaba", "House", "Palace", "Corner", "Cafe", "Bistro",
    "Grill", "Eatery", "Hub", "Point", "Junction", "Lounge", "Bar & Grill",
    "Restaurant", "Diner", "Express", "Bites", "Bowl", "Curry House",
    "Food Court", "Tiffins", "Tandoor", "Wok", "Spice Garden",
    "Feast", "Table", "Plate", "Joint", "Spot",
]

def random_restaurant_name(rng):
    prefix = rng.choice(PREFIXES)
    suffix = rng.choice(SUFFIXES)
    return f"{prefix} {suffix}"

# ── Configuration ────────────────────────────────────────────────────────────
CITIES = {
    "New Delhi":   2500,
    "Bangalore":   2000,
    "Mumbai":      1800,
    "Hyderabad":   1200,
    "Pune":        1000,
    "Chennai":      900,
    "Kolkata":      750,
    "Ahmedabad":    600,
    "Jaipur":       450,
    "Chandigarh":   300,
}

CUISINES = [
    "North Indian", "South Indian", "Chinese", "Fast Food", "Italian",
    "Continental", "Mughlai", "Biryani", "Desserts", "Cafe",
    "Pizza", "Burgers", "Seafood", "Thai", "Mexican",
    "Japanese", "Street Food", "Bakery", "Kerala", "Bengali",
]

# Cuisine popularity weights (higher = more common)
CUISINE_WEIGHTS = [
    18, 15, 14, 12, 8,
    7,  7,  6,  5,  5,
    4,  4,  3,  2,  2,
    1,  3,  2,  1,  1,
]

PRICE_RANGES = [1, 2, 3, 4]          # 1=cheap … 4=fine dining
PRICE_LABELS = {1: "₹", 2: "₹₹", 3: "₹₹₹", 4: "₹₹₹₹"}

# Approximate average-cost-for-two per price range (INR)
COST_MAP = {1: (100, 300), 2: (300, 700), 3: (700, 1400), 4: (1400, 3000)}


# ── Helpers ──────────────────────────────────────────────────────────────────
def rand_rating(price_range, online_delivery, table_booking):
    """Simulate realistic ratings influenced by features."""
    base = np.random.normal(loc=3.5, scale=0.7)
    base += (price_range - 1) * 0.08
    base += 0.1 if online_delivery else 0
    base += 0.15 if table_booking else 0
    base += np.random.normal(0, 0.15)
    return round(np.clip(base, 1.0, 5.0), 1)


def rand_votes(rating):
    """Higher-rated restaurants tend to get more votes."""
    scale = int(rating * 80)
    return max(1, int(np.random.exponential(scale)))


def rand_cost(price_range):
    lo, hi = COST_MAP[price_range]
    return int(np.random.uniform(lo, hi))


# ── Generation ───────────────────────────────────────────────────────────────
rows = []
restaurant_id = 1
rng = np.random.default_rng(42)   # separate RNG for names so seeds stay stable

# Track used names to avoid exact duplicates
used_names = set()

def unique_name(rng):
    for _ in range(20):
        name = random_restaurant_name(rng)
        if name not in used_names:
            used_names.add(name)
            return name
    # fallback with a number suffix
    name = random_restaurant_name(rng) + f" {restaurant_id}"
    used_names.add(name)
    return name

for city, count in CITIES.items():
    for _ in range(count):
        price_range   = np.random.choice(PRICE_RANGES, p=[0.35, 0.35, 0.20, 0.10])
        online_del    = bool(np.random.choice([True, False], p=[0.55, 0.45]))
        table_booking = bool(np.random.choice([True, False], p=[0.30, 0.70]))
        rating        = rand_rating(price_range, online_del, table_booking)
        votes         = rand_votes(rating)
        avg_cost      = rand_cost(price_range)

        # Pick 1–3 cuisines
        n_cuisines = np.random.choice([1, 2, 3], p=[0.45, 0.40, 0.15])
        w = np.array(CUISINE_WEIGHTS, dtype=float)
        w /= w.sum()
        chosen = np.random.choice(CUISINES, size=n_cuisines, replace=False, p=w)
        cuisine_str = ", ".join(chosen)

        rows.append({
            "restaurant_id":         restaurant_id,
            "restaurant_name":       unique_name(rng),
            "city":                  city,
            "cuisines":              cuisine_str,
            "average_cost_for_two":  avg_cost,
            "price_range":           price_range,
            "has_online_delivery":   1 if online_del    else 0,
            "has_table_booking":     1 if table_booking else 0,
            "aggregate_rating":      rating,
            "votes":                 votes,
            "rating_text":           (
                "Excellent" if rating >= 4.5 else
                "Very Good" if rating >= 4.0 else
                "Good"      if rating >= 3.5 else
                "Average"   if rating >= 2.5 else
                "Poor"
            ),
        })
        restaurant_id += 1

df = pd.DataFrame(rows)
df.to_csv("zomato.csv", index=False)
print(f"✅  Dataset saved → zomato.csv  ({len(df):,} restaurants)")
print(df.head())
