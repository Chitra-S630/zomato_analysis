# -*- coding: utf-8 -*-
"""
export_charts.py
Generates and saves all analysis charts as PNG files in the ./charts/ folder.
Useful for reports, slide decks, or README previews.

Run:  python export_charts.py
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import pandas as pd

import analysis as az

# ── Setup ─────────────────────────────────────────────────────────────────────
df = az.load_data("zomato.csv")
os.makedirs("charts", exist_ok=True)

ZOMATO_RED = "#E23744"
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({
    "figure.facecolor": "#1e1e2e",
    "axes.facecolor":   "#2a2a3c",
    "axes.edgecolor":   "#3a3a4c",
    "axes.labelcolor":  "#e0e0e0",
    "xtick.color":      "#e0e0e0",
    "ytick.color":      "#e0e0e0",
    "text.color":       "#e0e0e0",
    "grid.color":       "#3a3a4c",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
})

def save(name):
    path = f"charts/{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅  {path}")


print("Exporting charts…\n")

# 1. Restaurant count by city ─────────────────────────────────────────────────
data = az.restaurant_count_by_city(df)
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(data.index, data.values, color=ZOMATO_RED, edgecolor="none", alpha=0.9)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=9)
ax.set_title("Restaurant Count by City", fontsize=14, fontweight="bold")
ax.set_xlabel("City"); ax.set_ylabel("Number of Restaurants")
plt.xticks(rotation=25, ha="right")
save("01_restaurant_count_by_city")

# 2. Cuisine popularity ────────────────────────────────────────────────────────
data = az.cuisine_popularity(df, top_n=15).sort_values()
fig, ax = plt.subplots(figsize=(9, 6))
colors = sns.color_palette("YlOrRd", len(data))
bars = ax.barh(data.index, data.values, color=colors, edgecolor="none")
for bar in bars:
    ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
            f"{int(bar.get_width()):,}", va="center", fontsize=8)
ax.set_title("Most Popular Cuisines", fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Restaurants")
save("02_cuisine_popularity")

# 3. Top-rated cuisines ───────────────────────────────────────────────────────
data = az.top_rated_cuisines(df).head(12).sort_values("avg_rating")
fig, ax = plt.subplots(figsize=(9, 6))
colors = sns.color_palette("Greens", len(data))
bars = ax.barh(data["cuisine"], data["avg_rating"], color=colors, edgecolor="none")
for bar in bars:
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
            f"{bar.get_width():.2f}", va="center", fontsize=8)
ax.set_xlim(0, 5.5)
ax.set_title("Top-Rated Cuisines (Average Rating)", fontsize=14, fontweight="bold")
ax.set_xlabel("Average Rating")
save("03_top_rated_cuisines")

# 4. Rating distribution ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(df["aggregate_rating"].dropna(), bins=30, color=ZOMATO_RED,
        edgecolor="#1e1e2e", alpha=0.85, density=False)
mean_r = df["aggregate_rating"].mean()
ax.axvline(mean_r, color="#f9a825", linestyle="--", linewidth=1.8,
           label=f"Mean = {mean_r:.2f}")
ax.set_title("Rating Distribution (1–5)", fontsize=14, fontweight="bold")
ax.set_xlabel("Aggregate Rating"); ax.set_ylabel("Number of Restaurants")
ax.legend()
save("04_rating_distribution")

# 5. Avg cost by city ─────────────────────────────────────────────────────────
data = az.avg_cost_by_city(df)
fig, ax = plt.subplots(figsize=(10, 5))
colors = sns.color_palette("Purples_r", len(data))
bars = ax.bar(data["city"], data["avg_cost"], color=colors, edgecolor="none", alpha=0.9)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f"₹{int(bar.get_height())}", ha="center", va="bottom", fontsize=8)
ax.set_title("Average Cost for Two by City (₹)", fontsize=14, fontweight="bold")
ax.set_xlabel("City"); ax.set_ylabel("Average Cost (₹)")
plt.xticks(rotation=25, ha="right")
save("05_avg_cost_by_city")

# 6. Price range vs rating ────────────────────────────────────────────────────
data = az.price_range_vs_rating(df)
fig, ax = plt.subplots(figsize=(8, 5))
palette = ["#42a5f5", "#26c6da", "#26a69a", "#66bb6a"]
bars = ax.bar(data["label"], data["avg_rating"], color=palette, edgecolor="none", alpha=0.9)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=10)
ax.set_ylim(0, 5.5)
ax.set_title("Price Range vs Average Rating", fontsize=14, fontweight="bold")
ax.set_xlabel("Price Range"); ax.set_ylabel("Average Rating")
save("06_price_range_vs_rating")

# 7. Online delivery – donut + bar ────────────────────────────────────────────
stats = az.online_delivery_stats(df)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
# Donut
wedge_sizes  = [stats["pct"], 100 - stats["pct"]]
wedge_colors = [ZOMATO_RED, "#3a3a4c"]
ax1.pie(wedge_sizes, labels=["With Delivery", "Without"],
        colors=wedge_colors, autopct="%1.1f%%", startangle=90,
        wedgeprops=dict(width=0.55))
ax1.set_title("Delivery Availability", fontsize=12, fontweight="bold")
# Bar
categories = ["With Delivery", "Without Delivery"]
ratings    = [stats["rating_with"], stats["rating_without"]]
bars = ax2.bar(categories, ratings, color=[ZOMATO_RED, "#78909c"],
               edgecolor="none", width=0.45)
for bar in bars:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f"★ {bar.get_height():.2f}", ha="center", va="bottom", fontsize=11)
ax2.set_ylim(0, 5.5); ax2.set_ylabel("Average Rating")
ax2.set_title("Delivery vs Rating", fontsize=12, fontweight="bold")
plt.suptitle("Online Delivery Analysis", fontsize=14, fontweight="bold")
save("07_online_delivery")

# 8. Table booking ────────────────────────────────────────────────────────────
stats = az.table_booking_stats(df)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
wedge_sizes  = [stats["pct"], 100 - stats["pct"]]
ax1.pie(wedge_sizes, labels=["Table Booking", "No Booking"],
        colors=["#66bb6a", "#ef5350"], autopct="%1.1f%%", startangle=90,
        wedgeprops=dict(width=0.55))
ax1.set_title("Table Booking Availability", fontsize=12, fontweight="bold")
ratings = [stats["rating_with"], stats["rating_without"]]
bars = ax2.bar(["With Booking", "Without Booking"], ratings,
               color=["#66bb6a", "#ef5350"], edgecolor="none", width=0.45)
for bar in bars:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f"★ {bar.get_height():.2f}", ha="center", va="bottom", fontsize=11)
ax2.set_ylim(0, 5.5); ax2.set_ylabel("Average Rating")
ax2.set_title("Booking vs Rating", fontsize=12, fontweight="bold")
plt.suptitle("Table Booking Analysis", fontsize=14, fontweight="bold")
save("08_table_booking")

# 9. Votes vs Rating scatter ──────────────────────────────────────────────────
data = az.votes_vs_rating(df, sample=1500)
fig, ax = plt.subplots(figsize=(9, 6))
sc = ax.scatter(data["votes"], data["aggregate_rating"],
                alpha=0.4, s=20, c=data["aggregate_rating"],
                cmap="RdYlGn", vmin=1, vmax=5)
plt.colorbar(sc, ax=ax, label="Rating")
# Trend line
z = np.polyfit(data["votes"], data["aggregate_rating"], 1)
p = np.poly1d(z)
xline = np.linspace(data["votes"].min(), data["votes"].max(), 200)
ax.plot(xline, p(xline), color="#f9a825", linewidth=2, label="Trend")
ax.set_title("Votes vs Rating", fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Votes"); ax.set_ylabel("Rating")
ax.legend()
save("09_votes_vs_rating")

# 10. Cost vs Rating scatter ──────────────────────────────────────────────────
data = az.cost_vs_rating(df, sample=1500)
fig, ax = plt.subplots(figsize=(9, 6))
sc = ax.scatter(data["average_cost_for_two"], data["aggregate_rating"],
                alpha=0.4, s=20, c=data["aggregate_rating"],
                cmap="RdYlGn", vmin=1, vmax=5)
plt.colorbar(sc, ax=ax, label="Rating")
z = np.polyfit(data["average_cost_for_two"], data["aggregate_rating"], 1)
p = np.poly1d(z)
xline = np.linspace(data["average_cost_for_two"].min(), data["average_cost_for_two"].max(), 200)
ax.plot(xline, p(xline), color="#66bb6a", linewidth=2, label="Trend")
ax.set_title("Cost vs Rating – Does Expensive = Better?", fontsize=14, fontweight="bold")
ax.set_xlabel("Average Cost for Two (₹)"); ax.set_ylabel("Rating")
ax.legend()
save("10_cost_vs_rating")

# 11. City comparison bubble ──────────────────────────────────────────────────
city_cmp = az.city_comparison(df)
fig, ax  = plt.subplots(figsize=(9, 6))
scatter  = ax.scatter(
    city_cmp["avg_cost"], city_cmp["avg_rating"],
    s=city_cmp["total_restaurants"] / city_cmp["total_restaurants"].max() * 2000,
    c=city_cmp["avg_rating"], cmap="RdYlGn", vmin=1, vmax=5,
    alpha=0.8, edgecolors="#3a3a4c", linewidths=1,
)
for _, row in city_cmp.iterrows():
    ax.annotate(row["city"], (row["avg_cost"], row["avg_rating"]),
                textcoords="offset points", xytext=(5, 5), fontsize=8, color="#e0e0e0")
plt.colorbar(scatter, ax=ax, label="Avg Rating")
ax.set_title("City Comparison: Cost vs Rating (bubble = restaurant count)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Average Cost for Two (₹)"); ax.set_ylabel("Average Rating")
save("11_city_comparison")

print("\n🎉  All charts saved to ./charts/")
