
# -*- coding: utf-8 -*-
"""
app.py  Zomato Analysis Dashboard (Full Version)
Sections: Home | City Analysis | Cuisine Analysis | Cost Analysis |
          Restaurant Recommendation | ML Rating Predictor | Sentiment | Insights
Run:  python app.py  ->  http://127.0.0.1:8050
"""

import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

import analysis as az

# ── Data & model ──────────────────────────────────────────────────────────────
df           = az.load_data("zomato.csv")
ALL_CUISINES = az.get_all_cuisines(df)
ALL_CITIES   = az.get_all_cities(df)
REVIEWS_DF   = az.generate_reviews(df)
MODEL_RESULT = az.train_rating_model(df)
INSIGHTS     = az.generate_insights(df)

# ── Theme ─────────────────────────────────────────────────────────────────────
RED      = "#E23744"
DARK_BG  = "#1e1e2e"
CARD_BG  = "#2a2a3c"
TEXT_COL = "#e0e0e0"
SUBTEXT  = "#a0a0b8"
GREEN    = "#66bb6a"
PALETTE  = px.colors.qualitative.Bold

CARD = {
    "backgroundColor": "rgba(42,42,60,0.93)",
    "borderRadius": "12px",
    "padding": "18px",
    "marginBottom": "20px",
    "boxShadow": "0 4px 16px rgba(0,0,0,0.5)",
    "color": TEXT_COL,
}

PL = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT_COL, family="Segoe UI, sans-serif"),
    margin=dict(l=50, r=30, t=50, b=50),
)

def gx(fig):
    fig.update_xaxes(gridcolor="#3a3a4c", zeroline=False)
    fig.update_yaxes(gridcolor="#3a3a4c", zeroline=False)
    # Plotly built-in entrance animation
    fig.update_layout(
        transition={"duration": 600, "easing": "cubic-in-out"},
    )
    return fig

# ── Helpers ───────────────────────────────────────────────────────────────────
def kpi(title, value, sub="", color=RED):
    return dbc.Col(html.Div([
        html.P(title,  style={"color": SUBTEXT, "margin": "0", "fontSize": "12px"}),
        html.H3(value, style={"color": color,   "margin": "4px 0", "fontWeight": "700"}),
        html.P(sub,    style={"color": SUBTEXT, "margin": "0", "fontSize": "11px"}),
    ], style=CARD, className="kpi-card"), xs=12, sm=6, md=3)

def section(title, children):
    return html.Div([
        html.H5(title, style={"color": TEXT_COL, "marginBottom": "12px"}),
        *children,
    ], style=CARD, className="section-card")

def tab_s():
    return {"backgroundColor": CARD_BG, "color": SUBTEXT,
            "borderRadius": "8px 8px 0 0", "padding": "10px 18px", "border": "none",
            "fontSize": "13px"}

def tab_sel():
    return {"backgroundColor": RED, "color": "white",
            "borderRadius": "8px 8px 0 0", "padding": "10px 18px",
            "fontWeight": "700", "border": "none", "fontSize": "13px"}

def dtable(data: pd.DataFrame, page=10):
    rename = {
        "restaurant_name":      "Restaurant",
        "city":                 "City",
        "cuisines":             "Cuisines",
        "aggregate_rating":     "Rating",
        "votes":                "Votes",
        "average_cost_for_two": "Cost(2)",
        "has_online_delivery":  "Delivery",
        "has_table_booking":    "Booking",
    }
    d = data.rename(columns={k: v for k, v in rename.items() if k in data.columns}).copy()
    if "Rating" in d.columns:
        d["Rating"] = d["Rating"].round(1)
    if "Cost(2)" in d.columns:
        d["Cost(2)"] = d["Cost(2)"].apply(lambda x: f"Rs.{int(x):,}" if pd.notna(x) else "-")
    if "Delivery" in d.columns:
        d["Delivery"] = d["Delivery"].map({1: "Yes", 0: "No"})
    if "Booking" in d.columns:
        d["Booking"] = d["Booking"].map({1: "Yes", 0: "No"})

    return dash_table.DataTable(
        data=d.to_dict("records"),
        columns=[{"name": c, "id": c} for c in d.columns],
        style_table={"overflowX": "auto"},
        style_header={"backgroundColor": "#1e1e2e", "color": TEXT_COL,
                      "fontWeight": "700", "border": "1px solid #3a3a4c"},
        style_cell={"backgroundColor": CARD_BG, "color": TEXT_COL,
                    "border": "1px solid #3a3a4c", "padding": "9px 13px",
                    "fontSize": "13px", "maxWidth": "220px",
                    "overflow": "hidden", "textOverflow": "ellipsis"},
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": "#252535"},
        ],
        page_size=page,
        sort_action="native",
    )

# ── App init ──────────────────────────────────────────────────────────────────
# ANIM_CSS must be defined before app.index_string uses it
ANIM_CSS = """
/* ── Google Font ── */
body { font-family: 'Inter', 'Segoe UI', sans-serif !important; }

/* ── Keyframes ─────────────────────────────────────────────────────────────── */
@keyframes fadeSlideDown {
  from { opacity: 0; transform: translateY(-22px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeSlideUp {
  from { opacity: 0; transform: translateY(22px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn {
  from { opacity: 0; }
  to   { opacity: 1; }
}
@keyframes popIn {
  0%   { opacity: 0; transform: scale(0.85); }
  70%  { transform: scale(1.04); }
  100% { opacity: 1; transform: scale(1); }
}
@keyframes pulseBorder {
  0%,100% { box-shadow: 0 0 0 0 rgba(226,55,68,0.0); }
  50%      { box-shadow: 0 0 0 8px rgba(226,55,68,0.25); }
}
@keyframes shimmer {
  0%   { background-position: -400px 0; }
  100% { background-position: 400px 0; }
}
@keyframes headerGlow {
  0%,100% { box-shadow: 0 2px 10px rgba(226,55,68,0.5); }
  50%      { box-shadow: 0 4px 28px rgba(226,55,68,0.9); }
}
@keyframes floatIcon {
  0%,100% { transform: translateY(0px); }
  50%      { transform: translateY(-6px); }
}
@keyframes progressBar {
  from { width: 0%; }
  to   { width: 100%; }
}
@keyframes countUp {
  from { opacity: 0; letter-spacing: 4px; }
  to   { opacity: 1; letter-spacing: normal; }
}
@keyframes particleFloat {
  0%   { transform: translateY(0) rotate(0deg);   opacity: 1; }
  100% { transform: translateY(-80px) rotate(360deg); opacity: 0; }
}

/* ── Header ─────────────────────────────────────────────────────────────────── */
.zomato-header {
  animation: headerGlow 3s ease-in-out infinite;
  position: relative;
  overflow: hidden;
}
.zomato-header::after {
  content: '';
  position: absolute;
  top: 0; left: -100%;
  width: 60%; height: 100%;
  background: linear-gradient(90deg,transparent,rgba(255,255,255,0.12),transparent);
  animation: shimmer 3.5s infinite;
}
.zomato-header .header-logo {
  animation: floatIcon 3s ease-in-out infinite;
}
.zomato-header .header-title {
  animation: fadeSlideDown 0.7s ease both;
}
#tab-content {
  animation: fadeSlideUp 0.45s ease both;
}
.kpi-card {
  animation: popIn 0.5s ease both;
  transition: transform 0.2s ease, box-shadow 0.2s ease !important;
  cursor: default;
  position: relative;
  overflow: hidden;
}
.kpi-card:hover {
  transform: translateY(-5px) scale(1.03) !important;
  box-shadow: 0 10px 30px rgba(0,0,0,0.6) !important;
}
.kpi-card::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 3px;
  background: linear-gradient(90deg, #E23744, #ff9800, #E23744);
  background-size: 200%;
  animation: shimmer 2.5s infinite linear;
}
.kpi-card h3 { animation: countUp 0.8s ease both; }
.section-card {
  animation: fadeSlideUp 0.5s ease both;
  transition: box-shadow 0.25s ease !important;
}
.section-card:hover { box-shadow: 0 8px 32px rgba(226,55,68,0.18) !important; }
.dash-tab {
  transition: background 0.2s, color 0.2s, transform 0.15s !important;
}
.dash-tab:hover {
  background-color: rgba(226,55,68,0.15) !important;
  transform: translateY(-2px);
}
.dash-tab--selected { position: relative; }
.dash-tab--selected::after {
  content: '';
  position: absolute;
  bottom: 0; left: 20%; right: 20%;
  height: 2px;
  background: white;
  border-radius: 2px;
  animation: progressBar 0.4s ease;
}
.zom-btn {
  position: relative;
  overflow: hidden;
  transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
.zom-btn:hover {
  transform: translateY(-2px) scale(1.03) !important;
  box-shadow: 0 6px 20px rgba(226,55,68,0.45) !important;
}
.zom-btn:active { transform: scale(0.97) !important; }
.zom-btn::after {
  content: '';
  position: absolute;
  inset: 0;
  background: rgba(255,255,255,0.15);
  opacity: 0;
  transition: opacity 0.2s;
}
.zom-btn:hover::after { opacity: 1; }
.ml-btn { transition: transform 0.15s ease, box-shadow 0.15s ease !important; }
.ml-btn:hover {
  transform: translateY(-2px) scale(1.03) !important;
  box-shadow: 0 6px 20px rgba(66,165,245,0.45) !important;
}
.insight-card { transition: transform 0.2s ease, box-shadow 0.2s ease !important; }
.insight-card:hover {
  transform: translateX(6px) !important;
  box-shadow: 0 6px 22px rgba(0,0,0,0.5) !important;
}
#ml-output span { animation: popIn 0.5s ease both; }
.js-plotly-plot { animation: fadeIn 0.6s ease both; }
.dash-spreadsheet-container tr:hover td {
  background-color: rgba(226,55,68,0.08) !important;
  transition: background-color 0.15s ease;
}
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: #1e1e2e; }
::-webkit-scrollbar-thumb { background: #E23744; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #ff6b6b; }
.food-particle {
  position: fixed;
  font-size: 20px;
  pointer-events: none;
  z-index: 0;
  animation: particleFloat 6s ease-in infinite;
  opacity: 0.13;
  user-select: none;
}
.kpi-card:nth-child(1) { animation-delay: 0.0s; }
.kpi-card:nth-child(2) { animation-delay: 0.1s; }
.kpi-card:nth-child(3) { animation-delay: 0.2s; }
.kpi-card:nth-child(4) { animation-delay: 0.3s; }
.section-card:nth-child(1) { animation-delay: 0.05s; }
.section-card:nth-child(2) { animation-delay: 0.15s; }
.section-card:nth-child(3) { animation-delay: 0.25s; }
#rec-output > div { animation: fadeSlideUp 0.4s ease both; }
#ml-output {
  animation: pulseBorder 2s ease infinite;
  border-radius: 8px;
  padding: 4px 10px;
}
"""

app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.CYBORG,
        "https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap",
    ],
    suppress_callback_exceptions=True,
    title="Zomato Analysis",
)
server = app.server

# ── Inject animations via index_string ───────────────────────────────────────
app.index_string = '''
<!DOCTYPE html>
<html>
<head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    {%css%}
    <style>
''' + ANIM_CSS + '''
    </style>
</head>
<body>
    {%app_entry%}
    <footer>
        {%config%}
        {%scripts%}
        {%renderer%}
    </footer>
</body>
</html>
'''

_del = az.online_delivery_stats(df)
_bk  = az.table_booking_stats(df)

BG_STYLE = {
    "backgroundColor": DARK_BG,
    "minHeight": "100vh",
    "fontFamily": "Segoe UI",
    "backgroundImage": (
        "linear-gradient(rgba(30,30,46,0.93),rgba(30,30,46,0.93)),"
        "url('https://images.unsplash.com/photo-1517248135467-4c7edcad34c4"
        "?w=1600&auto=format&fit=crop&q=80')"
    ),
    "backgroundSize": "cover",
    "backgroundPosition": "center",
    "backgroundAttachment": "fixed",
}

app.layout = html.Div(style=BG_STYLE, children=[

    # Decorative food particles
    html.Div([
        html.Span("🍕", className="food-particle", style={"left":"5%",  "animationDelay":"0s",   "animationDuration":"7s"}),
        html.Span("🍜", className="food-particle", style={"left":"15%", "animationDelay":"1s",   "animationDuration":"9s"}),
        html.Span("🍔", className="food-particle", style={"left":"30%", "animationDelay":"2s",   "animationDuration":"6s"}),
        html.Span("🍣", className="food-particle", style={"left":"50%", "animationDelay":"0.5s", "animationDuration":"8s"}),
        html.Span("🍛", className="food-particle", style={"left":"70%", "animationDelay":"1.5s", "animationDuration":"7.5s"}),
        html.Span("🥗", className="food-particle", style={"left":"85%", "animationDelay":"3s",   "animationDuration":"9s"}),
        html.Span("🍦", className="food-particle", style={"left":"92%", "animationDelay":"2.5s", "animationDuration":"6.5s"}),
    ]),

    # Header
    html.Div([
        html.Img(
            src="https://b.zmtcdn.com/web_assets/b40b97e677bc7b2ca77c58c61db266fe1603954218.png",
            className="header-logo",
            style={"height": "34px", "marginRight": "12px"},
        ),
        html.Span("Zomato Restaurant Analysis Dashboard",
                  className="header-title",
                  style={"color": "white", "fontSize": "24px", "fontWeight": "700"}),
    ], className="zomato-header",
       style={"backgroundColor": RED, "padding": "13px 28px",
              "display": "flex", "alignItems": "center"}),

    dbc.Container(fluid=True, style={"padding": "22px"}, children=[

        # KPI strip
        dbc.Row([
            kpi("Total Restaurants", f"{len(df):,}",             "all cities"),
            kpi("Cities",            f"{df['city'].nunique()}",   "in dataset"),
            kpi("Online Delivery",   f"{_del['pct']}%",          "restaurants"),
            kpi("Table Booking",     f"{_bk['pct']}%",           "restaurants", GREEN),
        ], className="mb-2"),
        dbc.Row([
            kpi("Avg Rating",    f"{df['aggregate_rating'].mean():.2f} *", "overall"),
            kpi("Avg Cost / 2",  f"Rs.{df['average_cost_for_two'].mean():.0f}", ""),
            kpi("Total Votes",   f"{df['votes'].sum():,}",         "user votes"),
            kpi("Cuisines",      f"{len(ALL_CUISINES)}",           "unique types", "#FF9800"),
        ], className="mb-3"),

        # Tabs
        dcc.Tabs(id="tabs", value="home", children=[
            dcc.Tab(label="🏠 Home",                   value="home",      style=tab_s(), selected_style=tab_sel()),
            dcc.Tab(label="🏙️ City Analysis",          value="city",      style=tab_s(), selected_style=tab_sel()),
            dcc.Tab(label="🍜 Cuisine Analysis",        value="cuisine",   style=tab_s(), selected_style=tab_sel()),
            dcc.Tab(label="💰 Cost Analysis",           value="cost",      style=tab_s(), selected_style=tab_sel()),
            dcc.Tab(label="🔍 Recommendation",          value="rec",       style=tab_s(), selected_style=tab_sel()),
            dcc.Tab(label="🤖 ML Predictor",            value="ml",        style=tab_s(), selected_style=tab_sel()),
            dcc.Tab(label="💬 Sentiment",               value="sentiment", style=tab_s(), selected_style=tab_sel()),
            dcc.Tab(label="💡 Insights",                value="insights",  style=tab_s(), selected_style=tab_sel()),
        ], style={"marginBottom": "18px"}),

        html.Div(id="tab-content"),
    ]),
])

# ── Tab router ────────────────────────────────────────────────────────────────
@app.callback(Output("tab-content", "children"), Input("tabs", "value"))
def render(tab):
    if tab == "home":      return tab_home()
    if tab == "city":      return tab_city()
    if tab == "cuisine":   return tab_cuisine()
    if tab == "cost":      return tab_cost()
    if tab == "rec":       return tab_rec()
    if tab == "ml":        return tab_ml()
    if tab == "sentiment": return tab_sentiment()
    if tab == "insights":  return tab_insights()


# ══════════════════════════════════════════════════════════════════════════════
# TAB: HOME
# ══════════════════════════════════════════════════════════════════════════════
def tab_home():
    city_data = az.restaurant_count_by_city(df).reset_index()
    city_data.columns = ["city", "count"]

    fig_bar = gx(px.bar(city_data, x="city", y="count", color="count",
        color_continuous_scale=[[0,"#ff6b6b"],[1,RED]], text="count"))
    fig_bar.update_traces(textposition="outside", marker_line_width=0)
    fig_bar.update_coloraxes(showscale=False)
    fig_bar.update_layout(xaxis_title="City", yaxis_title="Restaurants", **PL)

    fig_hist = gx(px.histogram(df, x="aggregate_rating", nbins=28,
        color_discrete_sequence=[RED], opacity=0.85))
    fig_hist.update_layout(xaxis_title="Rating", yaxis_title="Count", bargap=0.04, **PL)
    mean_r = df["aggregate_rating"].mean()
    fig_hist.add_vline(x=mean_r, line_dash="dash", line_color="#f9a825",
        annotation_text=f"Mean {mean_r:.2f}", annotation_font_color="#f9a825")

    top10 = az.top_restaurants_overall(df, 10)

    return html.Div([
        dbc.Row([
            dbc.Col(section("Restaurant Count by City",
                [dcc.Graph(figure=fig_bar, config={"displayModeBar": False})]), md=7),
            dbc.Col(section("Rating Distribution",
                [dcc.Graph(figure=fig_hist, config={"displayModeBar": False})]), md=5),
        ]),
        section("Top 10 Restaurants Overall", [dtable(top10)]),
    ])


# ══════════════════════════════════════════════════════════════════════════════
# TAB: CITY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def tab_city():
    cmp = az.city_comparison(df)

    fig_bubble = gx(px.scatter(cmp, x="avg_cost", y="avg_rating",
        size="total_restaurants", color="city", text="city",
        color_discrete_sequence=PALETTE, size_max=55))
    fig_bubble.update_traces(textposition="top center")
    fig_bubble.update_layout(xaxis_title="Avg Cost (Rs.)",
        yaxis_title="Avg Rating", showlegend=False, **PL)

    fig_rating = gx(px.bar(cmp.sort_values("avg_rating"),
        x="avg_rating", y="city", orientation="h",
        color="avg_rating", color_continuous_scale=[[0,"#f06292"],[1,"#e91e63"]],
        text=cmp.sort_values("avg_rating")["avg_rating"].round(2)))
    fig_rating.update_traces(textposition="outside", marker_line_width=0)
    fig_rating.update_coloraxes(showscale=False)
    fig_rating.update_layout(xaxis_title="Avg Rating", yaxis_title="", xaxis_range=[0,5.5], **PL)

    top_city = az.top_restaurant_per_city(df)

    return html.Div([
        dbc.Row([
            dbc.Col(section("City Comparison: Cost vs Rating (bubble = restaurant count)",
                [dcc.Graph(figure=fig_bubble, config={"displayModeBar": False})]), md=7),
            dbc.Col(section("Average Rating by City",
                [dcc.Graph(figure=fig_rating, config={"displayModeBar": False})]), md=5),
        ]),
        section("Best Restaurant in Each City", [dtable(top_city)]),
    ])


# ══════════════════════════════════════════════════════════════════════════════
# TAB: CUISINE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def tab_cuisine():
    pop  = az.cuisine_popularity(df, 15).reset_index()
    pop.columns = ["cuisine", "count"]

    fig_pop = gx(px.bar(pop.sort_values("count"), x="count", y="cuisine",
        orientation="h", color="count",
        color_continuous_scale=[[0,"#f9a825"],[1,"#e65100"]], text="count"))
    fig_pop.update_traces(textposition="outside", marker_line_width=0)
    fig_pop.update_coloraxes(showscale=False)
    fig_pop.update_layout(xaxis_title="Restaurants", yaxis_title="", **PL)

    rated = az.top_rated_cuisines(df).head(15)
    fig_rated = gx(px.bar(rated.sort_values("avg_rating"),
        x="avg_rating", y="cuisine", orientation="h",
        color="avg_rating", color_continuous_scale=[[0,"#81c784"],[1,"#1b5e20"]],
        text=rated.sort_values("avg_rating")["avg_rating"].round(2),
        hover_data=["count"]))
    fig_rated.update_traces(textposition="outside", marker_line_width=0)
    fig_rated.update_coloraxes(showscale=False)
    fig_rated.update_layout(xaxis_title="Avg Rating", yaxis_title="",
        xaxis_range=[0,5.5], **PL)

    return html.Div([
        dbc.Row([
            dbc.Col(section("Most Popular Cuisines",
                [dcc.Graph(figure=fig_pop, config={"displayModeBar": False})]), md=6),
            dbc.Col(section("Top-Rated Cuisines",
                [dcc.Graph(figure=fig_rated, config={"displayModeBar": False})]), md=6),
        ]),
    ])


# ══════════════════════════════════════════════════════════════════════════════
# TAB: COST ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def tab_cost():
    cost_city = az.avg_cost_by_city(df)
    fig_cost = gx(px.bar(cost_city, x="city", y="avg_cost", color="avg_cost",
        color_continuous_scale=[[0,"#ce93d8"],[1,"#6a1b9a"]],
        text=cost_city["avg_cost"].round(0).astype(int)))
    fig_cost.update_traces(texttemplate="Rs.%{text}", textposition="outside", marker_line_width=0)
    fig_cost.update_coloraxes(showscale=False)
    fig_cost.update_layout(xaxis_title="City", yaxis_title="Avg Cost for Two (Rs.)", **PL)

    pr = az.price_range_vs_rating(df)
    fig_pr = gx(px.bar(pr, x="label", y="avg_rating", color="avg_rating",
        color_continuous_scale=[[0,"#42a5f5"],[1,"#0d47a1"]],
        text=pr["avg_rating"].round(2), hover_data=["count"]))
    fig_pr.update_traces(textposition="outside", marker_line_width=0)
    fig_pr.update_coloraxes(showscale=False)
    fig_pr.update_layout(xaxis_title="Price Range", yaxis_title="Avg Rating",
        yaxis_range=[0,5.5], **PL)

    cdata = az.cost_vs_rating(df)
    fig_scatter = gx(px.scatter(cdata, x="average_cost_for_two", y="aggregate_rating",
        color="city", opacity=0.55, color_discrete_sequence=PALETTE,
        trendline="lowess", trendline_color_override=GREEN))
    fig_scatter.update_layout(xaxis_title="Avg Cost for Two (Rs.)",
        yaxis_title="Rating", showlegend=False, **PL)

    return html.Div([
        dbc.Row([
            dbc.Col(section("Average Cost for Two by City",
                [dcc.Graph(figure=fig_cost, config={"displayModeBar": False})]), md=12),
        ]),
        dbc.Row([
            dbc.Col(section("Price Range vs Rating",
                [dcc.Graph(figure=fig_pr, config={"displayModeBar": False})]), md=5),
            dbc.Col(section("Cost vs Rating Scatter (Does price = quality?)",
                [dcc.Graph(figure=fig_scatter, config={"displayModeBar": False})]), md=7),
        ]),
    ])

# ══════════════════════════════════════════════════════════════════════════════
# TAB: RESTAURANT RECOMMENDATION
# ══════════════════════════════════════════════════════════════════════════════
def tab_rec():
    city_opts    = [{"label": "All Cities", "value": "All"}] + \
                   [{"label": c, "value": c} for c in ALL_CITIES]
    cuisine_opts = [{"label": "All Cuisines", "value": "All"}] + \
                   [{"label": c, "value": c} for c in ALL_CUISINES]

    return html.Div([
        section("Restaurant Recommendation System", [
            html.P("Fill in your preferences and click Find Restaurants.",
                   style={"color": SUBTEXT, "marginBottom": "16px"}),
            dbc.Row([
                dbc.Col([
                    html.Label("City", style={"color": SUBTEXT, "fontSize": "12px"}),
                    dcc.Dropdown(id="rec-city", options=city_opts, value="All",
                        style={"color": "#111"}, clearable=False),
                ], md=3),
                dbc.Col([
                    html.Label("Cuisine", style={"color": SUBTEXT, "fontSize": "12px"}),
                    dcc.Dropdown(id="rec-cuisine", options=cuisine_opts, value="All",
                        style={"color": "#111"}, clearable=False),
                ], md=3),
                dbc.Col([
                    html.Label("Max Budget (Rs. for 2)", style={"color": SUBTEXT, "fontSize": "12px"}),
                    dcc.Input(id="rec-budget", type="number", value=1000, min=100, max=5000, step=100,
                        style={"width": "100%", "backgroundColor": CARD_BG,
                               "color": TEXT_COL, "border": "1px solid #3a3a4c",
                               "borderRadius": "4px", "padding": "8px"}),
                ], md=3),
                dbc.Col([
                    html.Label("Minimum Rating", style={"color": SUBTEXT, "fontSize": "12px"}),
                    dcc.Slider(id="rec-rating", min=1, max=5, step=0.5, value=3.5,
                        marks={i: str(i) for i in [1,2,3,4,5]},
                        tooltip={"placement": "bottom", "always_visible": True}),
                ], md=3),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col([
                    html.Button("Find Restaurants", id="rec-btn",
                        className="zom-btn",
                        style={"backgroundColor": RED, "color": "white",
                               "border": "none", "borderRadius": "6px",
                               "padding": "10px 24px", "fontWeight": "700",
                               "cursor": "pointer", "fontSize": "14px"}),
                ]),
            ]),
            html.Div(id="rec-output", style={"marginTop": "20px"}),
        ]),
    ])


@app.callback(
    Output("rec-output", "children"),
    Input("rec-btn", "n_clicks"),
    State("rec-city", "value"),
    State("rec-cuisine", "value"),
    State("rec-budget", "value"),
    State("rec-rating", "value"),
    prevent_initial_call=True,
)
def do_recommendation(_, city, cuisine, budget, min_rating):
    results = az.restaurant_recommendation(
        df, city=city, max_budget=budget,
        cuisine=cuisine, min_rating=min_rating or 0,
    )
    if results.empty:
        return html.P("No restaurants found. Try relaxing your filters.",
                      style={"color": "#ef5350", "marginTop": "10px"})
    return html.Div([
        html.P(f"Found {len(results)} restaurant(s) matching your criteria:",
               style={"color": GREEN, "fontWeight": "700"}),
        dtable(results),
    ])

# ══════════════════════════════════════════════════════════════════════════════
# TAB: ML RATING PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
def tab_ml():
    mr = MODEL_RESULT
    mae, r2 = mr["mae"], mr["r2"]

    # Feature importance chart
    imp = mr["importances"]
    fig_imp = gx(px.bar(
        x=list(imp.values()), y=list(imp.keys()),
        orientation="h",
        color=list(imp.values()),
        color_continuous_scale=[[0,"#42a5f5"],[1,RED]],
        text=[f"{v:.3f}" for v in imp.values()],
    ))
    fig_imp.update_traces(textposition="outside", marker_line_width=0)
    fig_imp.update_coloraxes(showscale=False)
    fig_imp.update_layout(xaxis_title="Importance", yaxis_title="", **PL)

    # Actual vs predicted scatter (test set, sample 500)
    yt = mr["y_test"].values[:500]
    yp = mr["y_pred"][:500]
    fig_ap = gx(px.scatter(x=yt, y=yp, opacity=0.5,
        color_discrete_sequence=[RED], labels={"x":"Actual","y":"Predicted"}))
    fig_ap.add_shape(type="line", x0=1, y0=1, x1=5, y1=5,
        line=dict(color="#f9a825", dash="dash", width=2))
    fig_ap.update_layout(xaxis_title="Actual Rating",
        yaxis_title="Predicted Rating", **PL)

    city_opts    = [{"label": c, "value": c} for c in ALL_CITIES]
    cuisine_opts = [{"label": c, "value": c} for c in ALL_CUISINES]

    return html.Div([
        # Model metrics
        dbc.Row([
            kpi("Model",       "Random Forest",  "150 trees, depth 8"),
            kpi("MAE",         f"{mae}",          "mean absolute error", GREEN),
            kpi("R2 Score",    f"{r2}",           "variance explained", "#42a5f5"),
            kpi("Train Split", "80 / 20",         "train/test"),
        ], className="mb-3"),

        dbc.Row([
            dbc.Col(section("Feature Importances",
                [dcc.Graph(figure=fig_imp, config={"displayModeBar": False})]), md=6),
            dbc.Col(section("Actual vs Predicted Ratings",
                [dcc.Graph(figure=fig_ap, config={"displayModeBar": False})]), md=6),
        ]),

        section("Predict a Rating", [
            html.P("Enter restaurant details to get a predicted rating.",
                   style={"color": SUBTEXT, "marginBottom": "14px"}),
            dbc.Row([
                dbc.Col([
                    html.Label("City", style={"color": SUBTEXT, "fontSize": "12px"}),
                    dcc.Dropdown(id="ml-city", options=city_opts, value=ALL_CITIES[0],
                        style={"color": "#111"}, clearable=False),
                ], md=3),
                dbc.Col([
                    html.Label("Primary Cuisine", style={"color": SUBTEXT, "fontSize": "12px"}),
                    dcc.Dropdown(id="ml-cuisine", options=cuisine_opts, value=ALL_CUISINES[0],
                        style={"color": "#111"}, clearable=False),
                ], md=3),
                dbc.Col([
                    html.Label("Cost for Two (Rs.)", style={"color": SUBTEXT, "fontSize": "12px"}),
                    dcc.Input(id="ml-cost", type="number", value=500, min=100, max=5000,
                        style={"width": "100%", "backgroundColor": CARD_BG,
                               "color": TEXT_COL, "border": "1px solid #3a3a4c",
                               "borderRadius": "4px", "padding": "8px"}),
                ], md=2),
                dbc.Col([
                    html.Label("Votes", style={"color": SUBTEXT, "fontSize": "12px"}),
                    dcc.Input(id="ml-votes", type="number", value=200, min=1, max=10000,
                        style={"width": "100%", "backgroundColor": CARD_BG,
                               "color": TEXT_COL, "border": "1px solid #3a3a4c",
                               "borderRadius": "4px", "padding": "8px"}),
                ], md=2),
                dbc.Col([
                    html.Label("Price Range (1-4)", style={"color": SUBTEXT, "fontSize": "12px"}),
                    dcc.Slider(id="ml-price", min=1, max=4, step=1, value=2,
                        marks={1:"1",2:"2",3:"3",4:"4"},
                        tooltip={"placement":"bottom","always_visible":True}),
                ], md=2),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col([
                    html.Label("Online Delivery", style={"color": SUBTEXT, "fontSize": "12px"}),
                    dcc.RadioItems(id="ml-delivery",
                        options=[{"label": " Yes", "value": 1}, {"label": " No", "value": 0}],
                        value=1, inline=True,
                        style={"color": TEXT_COL, "marginTop": "6px"}),
                ], md=3),
                dbc.Col([
                    html.Label("Table Booking", style={"color": SUBTEXT, "fontSize": "12px"}),
                    dcc.RadioItems(id="ml-booking",
                        options=[{"label": " Yes", "value": 1}, {"label": " No", "value": 0}],
                        value=0, inline=True,
                        style={"color": TEXT_COL, "marginTop": "6px"}),
                ], md=3),
                dbc.Col([
                    html.Button("Predict Rating", id="ml-btn",
                        className="ml-btn",
                        style={"backgroundColor": "#42a5f5", "color": "white",
                               "border": "none", "borderRadius": "6px",
                               "padding": "10px 24px", "fontWeight": "700",
                               "cursor": "pointer", "fontSize": "14px",
                               "marginTop": "20px"}),
                ], md=3),
                dbc.Col([
                    html.Div(id="ml-output",
                        style={"marginTop": "16px", "fontSize": "22px", "fontWeight": "700"}),
                ], md=3),
            ]),
        ]),
    ])


@app.callback(
    Output("ml-output", "children"),
    Input("ml-btn", "n_clicks"),
    State("ml-city", "value"),
    State("ml-cuisine", "value"),
    State("ml-cost", "value"),
    State("ml-votes", "value"),
    State("ml-delivery", "value"),
    State("ml-booking", "value"),
    State("ml-price", "value"),
    prevent_initial_call=True,
)
def do_predict(_, city, cuisine, cost, votes, delivery, booking, price):
    pred = az.predict_rating(MODEL_RESULT, city, cuisine,
                             cost or 500, votes or 100,
                             delivery, booking, price or 2)
    color = GREEN if pred >= 4.0 else ("#f9a825" if pred >= 3.0 else "#ef5350")
    stars = int(round(pred))
    star_str = "*" * stars + " " * (5 - stars)
    return html.Span(f"Predicted: {pred} / 5  {star_str}", style={"color": color})

# ══════════════════════════════════════════════════════════════════════════════
# TAB: SENTIMENT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def tab_sentiment():
    stats = az.sentiment_stats(REVIEWS_DF)

    # Donut
    fig_donut = go.Figure(go.Pie(
        labels=["Positive", "Negative"],
        values=[stats["positive"], stats["negative"]],
        hole=0.6,
        marker_colors=[GREEN, "#ef5350"],
        textinfo="label+percent",
        textfont_color=TEXT_COL,
    ))
    fig_donut.add_annotation(text=f"{stats['pos_pct']}%<br>Positive",
        x=0.5, y=0.5, showarrow=False, font=dict(size=15, color=TEXT_COL))
    fig_donut.update_layout(**PL)

    # Sentiment by city
    by_city = stats["by_city"]
    fig_city = gx(px.bar(by_city, x="city", y="count", color="sentiment",
        color_discrete_map={"Positive": GREEN, "Negative": "#ef5350"},
        barmode="group", text="count"))
    fig_city.update_traces(textposition="outside")
    fig_city.update_layout(xaxis_title="City", yaxis_title="Reviews",
        legend_title="Sentiment", **PL)

    # Sentiment by rating bucket
    by_rating = stats["by_rating"]
    fig_rating = gx(px.bar(by_rating, x="rating", y="count", color="sentiment",
        color_discrete_map={"Positive": GREEN, "Negative": "#ef5350"},
        barmode="stack"))
    fig_rating.update_layout(xaxis_title="Rating", yaxis_title="Reviews",
        legend_title="Sentiment", **PL)

    # Sample reviews table
    sample = REVIEWS_DF.sample(min(20, len(REVIEWS_DF)), random_state=7)[
        ["restaurant_name", "city", "rating", "review", "sentiment"]
    ].rename(columns={"restaurant_name": "Restaurant", "city": "City",
                      "rating": "Rating", "review": "Review",
                      "sentiment": "Sentiment"})

    return html.Div([
        dbc.Row([
            kpi("Total Reviews",  f"{stats['total']:,}",           "analyzed"),
            kpi("Positive",       f"{stats['positive']:,}",        f"{stats['pos_pct']}%", GREEN),
            kpi("Negative",       f"{stats['negative']:,}",        f"{stats['neg_pct']}%", "#ef5350"),
            kpi("Cities",         f"{REVIEWS_DF['city'].nunique()}", "covered"),
        ], className="mb-3"),

        dbc.Row([
            dbc.Col(section("Overall Sentiment",
                [dcc.Graph(figure=fig_donut, config={"displayModeBar": False})]), md=4),
            dbc.Col(section("Sentiment by City",
                [dcc.Graph(figure=fig_city, config={"displayModeBar": False})]), md=8),
        ]),
        dbc.Row([
            dbc.Col(section("Sentiment by Rating",
                [dcc.Graph(figure=fig_rating, config={"displayModeBar": False})]), md=12),
        ]),
        section("Sample Reviews", [dtable(sample, page=8)]),
    ])


# ══════════════════════════════════════════════════════════════════════════════
# TAB: INSIGHTS & CONCLUSIONS
# ══════════════════════════════════════════════════════════════════════════════
def tab_insights():
    cards = []
    colors = [RED, GREEN, "#42a5f5", "#f9a825", "#ce93d8",
              "#66bb6a", "#ef5350", "#26c6da"]
    for i, txt in enumerate(INSIGHTS):
        cards.append(
            dbc.Col(html.Div([
                html.P(txt, style={"color": TEXT_COL, "margin": "0",
                                   "fontSize": "14px", "lineHeight": "1.6"}),
            ], style={**CARD,
                      "borderLeft": f"4px solid {colors[i % len(colors)]}",
                      "padding": "14px 18px"},
               className="insight-card"),
            md=6, className="mb-3")
        )

    # Votes vs rating scatter
    vdata = az.votes_vs_rating(df)
    fig_votes = gx(px.scatter(vdata, x="votes", y="aggregate_rating",
        color="city", opacity=0.55, color_discrete_sequence=PALETTE,
        trendline="lowess", trendline_color_override="#f9a825"))
    fig_votes.update_layout(xaxis_title="Votes", yaxis_title="Rating",
        showlegend=False, **PL)

    # Delivery + booking comparison side by side
    d = az.online_delivery_stats(df)
    b = az.table_booking_stats(df)
    fig_compare = go.Figure()
    fig_compare.add_trace(go.Bar(
        name="Online Delivery",
        x=["With", "Without"],
        y=[d["rating_with"], d["rating_without"]],
        marker_color=[RED, "#555"],
        text=[d["rating_with"], d["rating_without"]],
        textposition="outside",
    ))
    fig_compare.add_trace(go.Bar(
        name="Table Booking",
        x=["With", "Without"],
        y=[b["rating_with"], b["rating_without"]],
        marker_color=[GREEN, "#555"],
        text=[b["rating_with"], b["rating_without"]],
        textposition="outside",
        xaxis="x2", yaxis="y2",
    ))
    fig_compare.update_layout(
        **PL,
        barmode="group",
        xaxis=dict(domain=[0, 0.45], anchor="y"),
        yaxis=dict(range=[0,5.5], title="Avg Rating", anchor="x", gridcolor="#3a3a4c"),
        xaxis2=dict(domain=[0.55, 1.0], anchor="y2"),
        yaxis2=dict(range=[0,5.5], title="Avg Rating", anchor="x2", gridcolor="#3a3a4c"),
        annotations=[
            dict(text="Online Delivery Impact", x=0.22, y=1.05,
                 xref="paper", yref="paper", showarrow=False,
                 font=dict(color=SUBTEXT, size=12)),
            dict(text="Table Booking Impact", x=0.77, y=1.05,
                 xref="paper", yref="paper", showarrow=False,
                 font=dict(color=SUBTEXT, size=12)),
        ],
    )

    return html.Div([
        html.Div([
            html.H5("Key Insights & Conclusions",
                    style={"color": TEXT_COL, "marginBottom": "18px"}),
            dbc.Row(cards),
        ], style=CARD),

        dbc.Row([
            dbc.Col(section("Votes vs Rating (trend line)",
                [dcc.Graph(figure=fig_votes, config={"displayModeBar": False})]), md=6),
            dbc.Col(section("Feature Impact on Ratings",
                [dcc.Graph(figure=fig_compare, config={"displayModeBar": False})]), md=6),
        ]),
    ])


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)
