import gradio as gr
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

os.makedirs("outputs", exist_ok=True)

def analyze_sales(file):
    # Load data
    df = pd.read_csv(file.name)

    # ---------------- Cleaning ----------------
    df.dropna(subset=[
        'CustomerID', 'ShippingCost', 'WarehouseLocation',
        'Quantity', 'UnitPrice', 'Discount'
    ], inplace=True)

    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')

    # ---------------- Feature Engineering ----------------
    df['Total_Sales'] = df['Quantity'] * df['UnitPrice'] * (1 - df['Discount'])

    # ---------------- Top Products ----------------
    top_products = (
        df.groupby('Description')['Total_Sales']
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    plt.figure(figsize=(8,5))
    top_products.sort_values().plot(kind='barh')
    plt.title("Top 10 Products by Sales")
    plt.tight_layout()
    top_products_path = "outputs/top_products.png"
    plt.savefig(top_products_path)
    plt.close()

    # ---------------- Top Customers ----------------
    top_customers = (
        df.groupby('CustomerID')['Total_Sales']
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    plt.figure(figsize=(8,5))
    top_customers.sort_values().plot(kind='barh')
    plt.title("Top 10 Customers by Sales")
    plt.tight_layout()
    top_customers_path = "outputs/top_customers.png"
    plt.savefig(top_customers_path)
    plt.close()

    # ---------------- Monthly Trend ----------------
    df['Month'] = df['InvoiceDate'].dt.to_period('M')
    monthly_sales = df.groupby('Month')['Total_Sales'].sum()

    plt.figure(figsize=(8,5))
    monthly_sales.plot(marker='o')
    plt.title("Monthly Sales Trend")
    plt.tight_layout()
    monthly_trend_path = "outputs/monthly_trend.png"
    plt.savefig(monthly_trend_path)
    plt.close()

    # ---------------- Machine Learning ----------------
    X = df[['UnitPrice', 'Discount', 'ShippingCost']]
    y = df['Quantity']   # ✅ no data leakage

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = round(mean_squared_error(y_test, y_pred), 2)
    r2 = round(r2_score(y_test, y_pred), 4)

    metrics_text = f"""
    Mean Squared Error (MSE): {mse}
    R² Score: {r2}
    """

    return (
        top_products_path,
        top_customers_path,
        monthly_trend_path,
        metrics_text
    )

# ---------------- Gradio UI ----------------
interface = gr.Interface(
    fn=analyze_sales,
    inputs=gr.File(label="Upload Sales CSV File"),
    outputs=[
        gr.Image(label="Top 10 Products"),
        gr.Image(label="Top 10 Customers"),
        gr.Image(label="Monthly Sales Trend"),
        gr.Textbox(label="ML Results")
    ],
    title="📊 Sales Data Analysis & Prediction",
    description="Upload a sales CSV file to analyze top products, customers, trends, and predict sales quantity using Linear Regression."
)

if __name__ == "__main__":
    interface.launch()