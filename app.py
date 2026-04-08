import os
import json
import uuid
import math
from datetime import datetime
from datetime import timedelta

import matplotlib
import pandas as pd
from flask import flash, Flask, jsonify, redirect, render_template, request, send_from_directory, session, url_for
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from werkzeug.security import check_password_hash, generate_password_hash

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
CHART_DIR = os.path.join(BASE_DIR, "ui", "static", "charts")
REPORT_DIR = os.path.join(BASE_DIR, "data", "reports")
USERS_FILE = os.path.join(BASE_DIR, "data", "users.json")
APP_NAME = "AutoAnalytica Decision Support System"

app = Flask(__name__, template_folder=os.path.join("ui", "templates"), static_folder=os.path.join("ui", "static"))
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.secret_key = "luminaiq_nexus_demo_secret"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Keeps latest pipeline output for chatbot Q&A.
LAST_RESULTS = None


def load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_users(users):
    with open(USERS_FILE, "w", encoding="utf-8") as handle:
        json.dump(users, handle, indent=2)


def load_data(file_path):
    return pd.read_csv(file_path)


def clean_data(df):
    required_cols = ["Order_Date", "Region", "Category", "Product_Name", "Sales", "Profit", "Quantity"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    clean_df = df[required_cols].copy()
    clean_df = clean_df.dropna(subset=required_cols)
    clean_df["Order_Date"] = pd.to_datetime(clean_df["Order_Date"], errors="coerce")
    clean_df["Sales"] = pd.to_numeric(clean_df["Sales"], errors="coerce")
    clean_df["Profit"] = pd.to_numeric(clean_df["Profit"], errors="coerce")
    clean_df["Quantity"] = pd.to_numeric(clean_df["Quantity"], errors="coerce")
    clean_df = clean_df.dropna(subset=["Order_Date", "Sales", "Profit", "Quantity"])
    clean_df["Region"] = clean_df["Region"].astype(str).str.strip().str.title()
    clean_df["Category"] = clean_df["Category"].astype(str).str.strip().str.title()
    clean_df["Product_Name"] = clean_df["Product_Name"].astype(str).str.strip()
    clean_df = clean_df.sort_values("Order_Date")
    return clean_df


def run_analysis(clean_df):
    total_sales = float(clean_df["Sales"].sum())
    total_profit = float(clean_df["Profit"].sum())
    total_quantity = float(clean_df["Quantity"].sum())
    top_products = (
        clean_df.groupby("Product_Name", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
        .head(5)
    )
    region_sales = (
        clean_df.groupby("Region", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
    )
    category_sales = (
        clean_df.groupby("Category", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
    )
    monthly_sales = (
        clean_df.assign(Month=clean_df["Order_Date"].dt.to_period("M").astype(str))
        .groupby("Month", as_index=False)["Sales"]
        .sum()
        .sort_values("Month")
    )
    return total_sales, total_profit, total_quantity, top_products, region_sales, category_sales, monthly_sales


def run_prediction(clean_df):
    daily_sales = (
        clean_df.groupby(clean_df["Order_Date"].dt.date, as_index=False)["Sales"]
        .sum()
        .sort_values("Order_Date")
    )
    daily_sales["Order_Date"] = pd.to_datetime(daily_sales["Order_Date"])
    daily_sales["day_index"] = (daily_sales["Order_Date"] - daily_sales["Order_Date"].min()).dt.days

    model = LinearRegression()
    model.fit(daily_sales[["day_index"]], daily_sales["Sales"])

    next_index = int(daily_sales["day_index"].max()) + 1
    next_day = daily_sales["Order_Date"].max() + timedelta(days=1)
    predicted_sales = float(model.predict(pd.DataFrame({"day_index": [next_index]}))[0])

    trend_slope = float(model.coef_[0])
    return daily_sales, predicted_sales, next_day.date().isoformat(), trend_slope


def build_inventory_and_demand(clean_df):
    total_days = max(1, int((clean_df["Order_Date"].max() - clean_df["Order_Date"].min()).days) + 1)

    inventory_df = (
        clean_df.groupby("Product_Name", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            total_profit=("Profit", "sum"),
            total_quantity=("Quantity", "sum"),
        )
        .sort_values("total_quantity", ascending=False)
    )

    inventory_df["avg_daily_demand"] = inventory_df["total_quantity"] / total_days
    inventory_df["estimated_current_stock"] = (
        inventory_df["avg_daily_demand"] * 5 + inventory_df["total_quantity"] * 0.15
    ).round().clip(lower=1)
    inventory_df["reorder_point"] = (inventory_df["avg_daily_demand"] * 7 + 2).apply(lambda x: math.ceil(float(x)))
    inventory_df["target_stock"] = (inventory_df["avg_daily_demand"] * 14 + 5).apply(lambda x: math.ceil(float(x)))
    inventory_df["days_to_stockout"] = (
        inventory_df["estimated_current_stock"] / inventory_df["avg_daily_demand"].replace(0, pd.NA)
    ).fillna(999).round(1)
    inventory_df["recommended_restock"] = (
        inventory_df["target_stock"] - inventory_df["estimated_current_stock"]
    ).clip(lower=0).round().astype(int)

    def _status(row):
        if row["days_to_stockout"] <= 3 or row["estimated_current_stock"] <= row["reorder_point"] * 0.6:
            return "Urgent"
        if row["days_to_stockout"] <= 7 or row["estimated_current_stock"] <= row["reorder_point"]:
            return "Restock Soon"
        return "Healthy"

    inventory_df["status"] = inventory_df.apply(_status, axis=1)

    demand_forecast_rows = []
    for product in inventory_df["Product_Name"]:
        product_daily = (
            clean_df[clean_df["Product_Name"] == product]
            .groupby(clean_df["Order_Date"].dt.date, as_index=False)["Quantity"]
            .sum()
            .sort_values("Order_Date")
        )
        product_daily["x"] = range(len(product_daily))

        if len(product_daily) >= 2:
            model = LinearRegression()
            model.fit(product_daily[["x"]], product_daily["Quantity"])
            horizon = pd.DataFrame({"x": [len(product_daily) + i for i in range(1, 8)]})
            pred_7_day = max(0.0, float(model.predict(horizon).sum()))
            trend = float(model.coef_[0])
        else:
            pred_7_day = float(product_daily["Quantity"].sum())
            trend = 0.0

        trend_label = "Rising" if trend > 0 else ("Falling" if trend < 0 else "Stable")
        demand_forecast_rows.append(
            {
                "Product_Name": product,
                "Predicted_7_Day_Demand": round(pred_7_day, 2),
                "Demand_Trend": trend_label,
            }
        )

    demand_forecast_df = pd.DataFrame(demand_forecast_rows)
    inventory_df = inventory_df.merge(demand_forecast_df, on="Product_Name", how="left")

    alerts_df = (
        inventory_df[inventory_df["status"] != "Healthy"]
        .sort_values(["days_to_stockout", "recommended_restock"], ascending=[True, False])
        .head(8)
    )

    return inventory_df, alerts_df, demand_forecast_df


def build_profit_optimization(clean_df):
    profit_df = (
        clean_df.groupby("Product_Name", as_index=False)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Quantity=("Quantity", "sum"),
        )
        .sort_values("Sales", ascending=False)
    )
    profit_df["Margin_Percent"] = (profit_df["Profit"] / profit_df["Sales"] * 100).replace([pd.NA, float("inf"), -float("inf")], 0).fillna(0).round(2)
    median_qty = float(profit_df["Quantity"].median()) if not profit_df.empty else 0.0

    def _price_action(row):
        if row["Margin_Percent"] < 8:
            return "Increase price 3-5% or reduce discount."
        if row["Margin_Percent"] < 15:
            return "Bundle with high-margin products."
        if row["Margin_Percent"] > 25 and row["Quantity"] < median_qty:
            return "Try small promo to increase volume."
        return "Maintain current pricing."

    profit_df["Recommendation"] = profit_df.apply(_price_action, axis=1)
    return profit_df.sort_values("Margin_Percent").head(8), profit_df.sort_values("Sales", ascending=False).head(8)


def build_customer_behavior(clean_df):
    category_mix = (
        clean_df.groupby("Category", as_index=False)["Quantity"]
        .sum()
        .sort_values("Quantity", ascending=False)
    )
    region_category = (
        clean_df.groupby(["Region", "Category"], as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
        .head(8)
    )
    avg_quantity = float(clean_df["Quantity"].mean()) if not clean_df.empty else 0.0
    top_combo = region_category.iloc[0] if not region_category.empty else None
    insights = []
    if top_combo is not None:
        insights.append(
            f"{top_combo['Region']} customers buy more {top_combo['Category']} products."
        )
    if not category_mix.empty:
        insights.append(f"{category_mix.iloc[0]['Category']} has the highest buying volume.")
    insights.append(f"Average items per order are {avg_quantity:.2f}.")
    return category_mix, region_category, insights


def build_customer_segments(clean_df):
    """
    K-Means segmentation proxy using available behavioral fields.
    Since customer_id/age is not present in the dataset, segmentation is built from
    order value, profit, quantity, category, and region mix.
    """
    seg_df = clean_df.copy()
    seg_df["Sales"] = seg_df["Sales"].astype(float)
    seg_df["Profit"] = seg_df["Profit"].astype(float)
    seg_df["Quantity"] = seg_df["Quantity"].astype(float)

    encoded = pd.get_dummies(seg_df[["Category", "Region"]], drop_first=False)
    model_df = pd.concat([seg_df[["Sales", "Profit", "Quantity"]], encoded], axis=1)

    if len(model_df) < 3:
        # Not enough samples for stable KMeans groups.
        fallback_rows = [
            {
                "Segment": "General Segment",
                "Orders": int(len(seg_df)),
                "Avg_Sales": round(float(seg_df["Sales"].mean()) if len(seg_df) else 0.0, 2),
                "Avg_Profit": round(float(seg_df["Profit"].mean()) if len(seg_df) else 0.0, 2),
                "Avg_Quantity": round(float(seg_df["Quantity"].mean()) if len(seg_df) else 0.0, 2),
                "Dominant_Category": seg_df["Category"].mode().iloc[0] if len(seg_df) else "N/A",
                "Dominant_Region": seg_df["Region"].mode().iloc[0] if len(seg_df) else "N/A",
                "Profile": "Balanced mixed buyers",
            }
        ]
        suggestions = [
            "Recommend top-selling category bundles to general audience.",
            "Use region-targeted campaigns for dominant region demand."
        ]
        return pd.DataFrame(fallback_rows), suggestions

    scaler = StandardScaler()
    X = scaler.fit_transform(model_df)
    n_clusters = 3 if len(model_df) >= 9 else 2
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    seg_df["cluster"] = kmeans.fit_predict(X)

    summary_rows = []
    suggestions = []

    for cid, grp in seg_df.groupby("cluster"):
        avg_sales = float(grp["Sales"].mean())
        avg_profit = float(grp["Profit"].mean())
        avg_qty = float(grp["Quantity"].mean())
        dom_cat = grp["Category"].mode().iloc[0]
        dom_region = grp["Region"].mode().iloc[0]

        if avg_sales >= seg_df["Sales"].quantile(0.66):
            profile = "High-value buyers"
            suggestion = f"Promote premium {dom_cat} offers in {dom_region}."
        elif avg_qty >= seg_df["Quantity"].quantile(0.66):
            profile = "Bulk-frequency buyers"
            suggestion = f"Offer quantity discounts and subscription packs for {dom_cat}."
        else:
            profile = "Value-conscious buyers"
            suggestion = f"Use combo deals and price alerts in {dom_region} for {dom_cat}."

        summary_rows.append(
            {
                "Segment": f"Segment {int(cid) + 1}",
                "Orders": int(len(grp)),
                "Avg_Sales": round(avg_sales, 2),
                "Avg_Profit": round(avg_profit, 2),
                "Avg_Quantity": round(avg_qty, 2),
                "Dominant_Category": dom_cat,
                "Dominant_Region": dom_region,
                "Profile": profile,
            }
        )
        suggestions.append(suggestion)

    segment_summary_df = pd.DataFrame(summary_rows).sort_values("Orders", ascending=False)
    return segment_summary_df, suggestions


def build_marketing_and_store_performance(clean_df, region_sales):
    channel_map = {
        "Technology": "Social Media + Influencer Campaigns",
        "Furniture": "Marketplace + Search Ads",
        "Office Supplies": "Email + B2B Outreach",
    }
    category_region = (
        clean_df.groupby(["Category", "Region"], as_index=False)
        .agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
        .sort_values(["Category", "Sales"], ascending=[True, False])
    )

    marketing_rows = []
    for category, group in category_region.groupby("Category"):
        best = group.sort_values("Sales", ascending=False).iloc[0]
        roi = (float(best["Profit"]) / float(best["Sales"]) * 100) if float(best["Sales"]) else 0.0
        marketing_rows.append(
            {
                "Category": category,
                "Best_Region": best["Region"],
                "Recommended_Channel": channel_map.get(category, "Mixed Digital Campaign"),
                "ROI_Proxy_Percent": round(roi, 2),
            }
        )
    marketing_df = pd.DataFrame(marketing_rows).sort_values("ROI_Proxy_Percent", ascending=False)

    monthly = clean_df.assign(Month=clean_df["Order_Date"].dt.to_period("M").astype(str))
    region_monthly = monthly.groupby(["Region", "Month"], as_index=False)["Sales"].sum()
    store_rows = []
    for region, group in region_monthly.groupby("Region"):
        group = group.sort_values("Month")
        first_sales = float(group.iloc[0]["Sales"])
        last_sales = float(group.iloc[-1]["Sales"])
        growth = ((last_sales - first_sales) / first_sales * 100) if first_sales else 0.0
        total_sales = float(group["Sales"].sum())
        share = (total_sales / float(region_sales["Sales"].sum()) * 100) if not region_sales.empty else 0.0
        store_rows.append(
            {
                "Region": region,
                "Region_Sales": round(total_sales, 2),
                "Sales_Share_Percent": round(share, 2),
                "Growth_Percent": round(growth, 2),
                "Store_Status": "Needs Attention" if growth < 0 else "Performing",
            }
        )
    store_perf_df = pd.DataFrame(store_rows).sort_values("Region_Sales", ascending=False)
    return marketing_df, store_perf_df


def build_supply_chain_recommendations(region_sales):
    lead_time_days = {"North": 4, "South": 2, "East": 3, "West": 5}
    transport_cost_index = {"North": 1.15, "South": 1.0, "East": 1.08, "West": 1.22}
    total_sales = float(region_sales["Sales"].sum()) if not region_sales.empty else 0.0

    rows = []
    for _, row in region_sales.iterrows():
        region = row["Region"]
        demand_share = (float(row["Sales"]) / total_sales * 100) if total_sales else 0.0
        lead = lead_time_days.get(region, 4)
        cost_idx = transport_cost_index.get(region, 1.1)
        if demand_share > 30 and lead >= 4:
            action = "Pre-position buffer stock and prioritize dispatch."
        elif demand_share > 20:
            action = "Maintain weekly replenishment plan."
        else:
            action = "Use bi-weekly consolidated shipments."
        rows.append(
            {
                "Region": region,
                "Demand_Share_Percent": round(demand_share, 2),
                "Predicted_Lead_Time_Days": lead,
                "Cost_Index": cost_idx,
                "Recommendation": action,
            }
        )
    return pd.DataFrame(rows).sort_values("Demand_Share_Percent", ascending=False)


def generate_insights(region_sales, category_sales, trend_slope, total_sales, total_profit, top_products, stock_alerts_df):
    best_region = region_sales.iloc[0]["Region"] if not region_sales.empty else "N/A"
    best_category = category_sales.iloc[0]["Category"] if not category_sales.empty else "N/A"
    profit_margin = (total_profit / total_sales * 100) if total_sales else 0.0

    if trend_slope > 0:
        trend_text = "Sales trend is increasing over time."
    elif trend_slope < 0:
        trend_text = "Sales trend is decreasing over time."
    else:
        trend_text = "Sales trend is stable."

    top_product = top_products.iloc[0]["Product_Name"] if not top_products.empty else "N/A"
    stock_message = (
        f"{stock_alerts_df.iloc[0]['Product_Name']} may run out soon. Restock immediately."
        if not stock_alerts_df.empty
        else "Current inventory is stable for all major products."
    )

    return [
        f"Sales are strongest in {best_region} region.",
        f"{best_category} is the best-performing category.",
        f"{top_product} is the top product by sales.",
        f"Overall profit margin is {profit_margin:.2f}%.",
        stock_message,
        trend_text,
    ]


def generate_charts(top_products, region_sales, category_sales, monthly_sales, daily_sales, next_day, predicted_sales):
    top_products_chart = os.path.join(CHART_DIR, "top_products.png")
    region_sales_chart = os.path.join(CHART_DIR, "region_sales.png")
    category_sales_chart = os.path.join(CHART_DIR, "category_sales.png")
    monthly_sales_chart = os.path.join(CHART_DIR, "monthly_sales.png")
    sales_forecast_chart = os.path.join(CHART_DIR, "sales_forecast.png")

    plt.figure(figsize=(8, 4))
    plt.bar(top_products["Product_Name"], top_products["Sales"], color="#2b8a3e")
    plt.title("Top Products by Sales")
    plt.xlabel("Product")
    plt.ylabel("Sales")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(top_products_chart)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.bar(region_sales["Region"], region_sales["Sales"], color="#1d6fd8")
    plt.title("Region-wise Sales")
    plt.xlabel("Region")
    plt.ylabel("Sales")
    plt.tight_layout()
    plt.savefig(region_sales_chart)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.bar(category_sales["Category"], category_sales["Sales"], color="#8d5ce6")
    plt.title("Category-wise Sales")
    plt.xlabel("Category")
    plt.ylabel("Sales")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(category_sales_chart)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(monthly_sales["Month"], monthly_sales["Sales"], marker="o", color="#11785b")
    plt.title("Monthly Sales Trend")
    plt.xlabel("Month")
    plt.ylabel("Sales")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(monthly_sales_chart)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(daily_sales["Order_Date"], daily_sales["Sales"], marker="o", label="Historical Sales")
    plt.scatter(pd.to_datetime(next_day), predicted_sales, color="red", label="Predicted Next Day Sales")
    plt.title("Sales Trend + Next Day Prediction")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(sales_forecast_chart)
    plt.close()

    return {
        "top_products": "charts/top_products.png",
        "region_sales": "charts/region_sales.png",
        "category_sales": "charts/category_sales.png",
        "monthly_sales": "charts/monthly_sales.png",
        "sales_forecast": "charts/sales_forecast.png",
    }


def run_pipeline(file_path):
    data = load_data(file_path)
    cleaned = clean_data(data)
    if cleaned.empty:
        raise ValueError("No valid rows after cleaning.")

    total_sales, total_profit, total_quantity, top_products, region_sales, category_sales, monthly_sales = run_analysis(cleaned)
    daily_sales, predicted_sales, next_day, trend_slope = run_prediction(cleaned)
    inventory_df, stock_alerts_df, demand_forecast_df = build_inventory_and_demand(cleaned)
    profit_risks_df, profit_top_df = build_profit_optimization(cleaned)
    category_mix_df, region_category_df, customer_behavior_insights = build_customer_behavior(cleaned)
    customer_segments_df, personalized_suggestions = build_customer_segments(cleaned)
    marketing_df, store_perf_df = build_marketing_and_store_performance(cleaned, region_sales)
    supply_chain_df = build_supply_chain_recommendations(region_sales)
    insights = generate_insights(
        region_sales, category_sales, trend_slope, total_sales, total_profit, top_products, stock_alerts_df
    )
    charts = generate_charts(top_products, region_sales, category_sales, monthly_sales, daily_sales, next_day, predicted_sales)
    avg_order_value = total_sales / len(cleaned) if len(cleaned) else 0.0
    profit_margin = (total_profit / total_sales * 100) if total_sales else 0.0

    return {
        "summary": {
            "total_rows": int(len(cleaned)),
            "total_sales": round(total_sales, 2),
            "total_profit": round(total_profit, 2),
            "total_quantity": round(total_quantity, 2),
            "avg_order_value": round(avg_order_value, 2),
            "profit_margin": round(profit_margin, 2),
        },
        "top_products": top_products.to_dict(orient="records"),
        "region_sales": region_sales.to_dict(orient="records"),
        "category_sales": category_sales.to_dict(orient="records"),
        "monthly_sales": monthly_sales.to_dict(orient="records"),
        "inventory_recommendations": inventory_df.round(2).to_dict(orient="records"),
        "stock_alerts": stock_alerts_df.round(2).to_dict(orient="records"),
        "demand_forecast_products": demand_forecast_df.round(2).to_dict(orient="records"),
        "profit_risk_products": profit_risks_df.round(2).to_dict(orient="records"),
        "profit_top_products": profit_top_df.round(2).to_dict(orient="records"),
        "customer_category_mix": category_mix_df.round(2).to_dict(orient="records"),
        "customer_region_category": region_category_df.round(2).to_dict(orient="records"),
        "customer_behavior_insights": customer_behavior_insights,
        "customer_segments": customer_segments_df.round(2).to_dict(orient="records"),
        "personalized_suggestions": personalized_suggestions,
        "marketing_recommendations": marketing_df.round(2).to_dict(orient="records"),
        "supply_chain_recommendations": supply_chain_df.round(2).to_dict(orient="records"),
        "store_performance": store_perf_df.round(2).to_dict(orient="records"),
        "prediction": {
            "next_day": next_day,
            "predicted_sales": round(predicted_sales, 2),
        },
        "insights": insights,
        "charts": charts,
    }


def answer_chat_question(question, results):
    if not results:
        return "Please run the pipeline first, then ask a question."

    q = (question or "").strip().lower()
    if not q:
        return "Ask something like: Which product sells most? or Which region is weak?"

    top_products = results.get("top_products", [])
    region_sales = results.get("region_sales", [])
    prediction = results.get("prediction", {})
    stock_alerts = results.get("stock_alerts", [])
    category_sales = results.get("category_sales", [])
    summary = results.get("summary", {})

    if any(k in q for k in ["most", "top product", "best product", "sells most"]):
        if not top_products:
            return "I could not find product sales data."
        item = top_products[0]
        return f"{item['Product_Name']} is the top-selling product with sales of {item['Sales']}."

    if any(k in q for k in ["weak region", "lowest region", "poor region", "region is weak"]):
        if not region_sales:
            return "I could not find region performance data."
        item = region_sales[-1]
        return f"{item['Region']} is the weakest region currently with sales of {item['Sales']}."

    if any(k in q for k in ["predict", "forecast", "next day", "tomorrow"]):
        if not prediction:
            return "Prediction data is unavailable."
        return f"Predicted sales for {prediction.get('next_day', 'next day')} are {prediction.get('predicted_sales', 0)}."

    if any(k in q for k in ["stock", "restock", "run out", "inventory"]):
        if stock_alerts:
            item = stock_alerts[0]
            return (
                f"{item['Product_Name']} needs attention. Status: {item['status']}, "
                f"days to stockout: {item['days_to_stockout']}, "
                f"recommended restock: {item['recommended_restock']} units."
            )
        return "No urgent stock alerts right now. Inventory looks healthy."

    if any(k in q for k in ["best category", "top category", "category"]):
        if not category_sales:
            return "Category data is unavailable."
        item = category_sales[0]
        return f"{item['Category']} is the top category with sales of {item['Sales']}."

    if any(k in q for k in ["profit", "margin"]):
        return (
            f"Total profit is {summary.get('total_profit', 0)} and "
            f"profit margin is {summary.get('profit_margin', 0)}%."
        )

    return "I can answer about top products, weak regions, forecasts, stock alerts, categories, and profit."


def save_report(results, input_filename):
    report_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    report_filename = f"pipeline_report_{report_id}.json"
    report_path = os.path.join(REPORT_DIR, report_filename)

    report_payload = {
        "report_id": report_id,
        "generated_at": datetime.now().isoformat(),
        "input_file": input_filename,
        "results": results,
    }

    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(report_payload, report_file, indent=2)
    return report_id, report_filename


def _save_uploaded_csv(file_obj):
    if not file_obj or file_obj.filename == "":
        raise ValueError("Please upload a CSV file.")
    if not file_obj.filename.lower().endswith(".csv"):
        raise ValueError("Only CSV files are supported.")

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], file_obj.filename)
    file_obj.save(file_path)
    return file_path


@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify({"status": "ok", "service": "luminus-backend"})


@app.route("/api/pipeline", methods=["POST"])
def api_pipeline():
    global LAST_RESULTS
    try:
        file = request.files.get("csv_file")
        file_path = _save_uploaded_csv(file)
        results = run_pipeline(file_path)
        LAST_RESULTS = results
        report_id, report_filename = save_report(results, os.path.basename(file_path))
        return jsonify(
            {
                "success": True,
                "results": results,
                "report": {
                    "report_id": report_id,
                    "filename": report_filename,
                    "download_url": f"/api/report/{report_filename}",
                },
            }
        )
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/chat", methods=["POST"])
def api_chat():
    try:
        payload = request.get_json(silent=True) or {}
        question = payload.get("question", "")
        answer = answer_chat_question(question, LAST_RESULTS)
        return jsonify({"success": True, "answer": answer})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/report/<path:filename>", methods=["GET"])
def download_report(filename):
    return send_from_directory(REPORT_DIR, filename, as_attachment=True)


@app.route("/", methods=["GET"])
def landing():
    # Enforce onboarding flow: Signup -> Login -> Dashboard.
    if "user_email" in session:
        return redirect(url_for("dashboard"))
    users = load_users()
    if not users:
        return redirect(url_for("signup"))
    return redirect(url_for("login"))


@app.route("/home", methods=["GET"])
def home():
    return render_template("home.html", app_name=APP_NAME, user_name=session.get("user_name"))


@app.route("/about", methods=["GET"])
def about():
    return render_template("about.html", app_name=APP_NAME, user_name=session.get("user_name"))


@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        message = request.form.get("message", "").strip()
        if not name or not email or not message:
            flash("Please fill all contact fields.", "error")
        else:
            flash("Thanks! Your message has been received.", "success")
    return render_template("contact.html", app_name=APP_NAME, user_name=session.get("user_name"))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not name or not email or not password:
            flash("All signup fields are required.", "error")
        elif password != confirm:
            flash("Password and Confirm Password do not match.", "error")
        else:
            users = load_users()
            if email in users:
                flash("Account already exists. Please login.", "error")
            else:
                users[email] = {
                    "name": name,
                    "password_hash": generate_password_hash(password),
                }
                save_users(users)
                flash("Signup successful. Please login.", "success")
                return redirect(url_for("login"))
    return render_template("signup.html", app_name=APP_NAME, user_name=session.get("user_name"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        users = load_users()
        user = users.get(email)
        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.", "error")
        else:
            session["user_email"] = email
            session["user_name"] = user["name"]
            flash("Login successful.", "success")
            return redirect(url_for("dashboard"))
    return render_template("login.html", app_name=APP_NAME, user_name=session.get("user_name"))


@app.route("/logout", methods=["GET"])
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))


@app.route("/dashboard", methods=["GET"])
def dashboard():
    if "user_email" not in session:
        flash("Please login to open dashboard.", "error")
        return redirect(url_for("login"))
    return render_template("index.html", app_name=APP_NAME, user_name=session.get("user_name"))


if __name__ == "__main__":
    app.run(debug=True)
