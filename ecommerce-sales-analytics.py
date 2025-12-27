# E-Commerce Sales Analytics Platform
# Complete End-to-End Data Analytics Project
# Author: Bhavana Dronavalli

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import sqlite3
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ==================== DATA GENERATION ====================
def generate_ecommerce_data(n_records=10000):
    """Generate synthetic e-commerce sales data"""
    np.random.seed(42)
    
    # Generate date range
    start_date = datetime(2022, 1, 1)
    dates = [start_date + timedelta(days=np.random.randint(0, 730)) for _ in range(n_records)]
    
    # Product categories
    categories = ['Electronics', 'Clothing', 'Home & Kitchen', 'Books', 'Sports', 'Beauty']
    
    # Generate data
    data = {
        'order_id': [f'ORD{str(i).zfill(6)}' for i in range(1, n_records + 1)],
        'order_date': dates,
        'customer_id': [f'CUST{str(np.random.randint(1, 2000)).zfill(5)}' for _ in range(n_records)],
        'product_category': np.random.choice(categories, n_records, p=[0.25, 0.20, 0.18, 0.15, 0.12, 0.10]),
        'product_price': np.random.uniform(10, 500, n_records).round(2),
        'quantity': np.random.randint(1, 6, n_records),
        'discount_percent': np.random.choice([0, 5, 10, 15, 20, 25], n_records, p=[0.3, 0.2, 0.2, 0.15, 0.1, 0.05]),
        'shipping_cost': np.random.uniform(5, 25, n_records).round(2),
        'customer_age': np.random.randint(18, 70, n_records),
        'customer_segment': np.random.choice(['Premium', 'Regular', 'Budget'], n_records, p=[0.2, 0.5, 0.3]),
        'region': np.random.choice(['North', 'South', 'East', 'West', 'Central'], n_records),
        'payment_method': np.random.choice(['Credit Card', 'Debit Card', 'UPI', 'Cash on Delivery'], n_records)
    }
    
    df = pd.DataFrame(data)
    
    # Calculate total amount
    df['total_amount'] = (df['product_price'] * df['quantity'] * 
                          (1 - df['discount_percent']/100) + df['shipping_cost']).round(2)
    
    # Add time features
    df['order_date'] = pd.to_datetime(df['order_date'])
    df['year'] = df['order_date'].dt.year
    df['month'] = df['order_date'].dt.month
    df['quarter'] = df['order_date'].dt.quarter
    df['day_of_week'] = df['order_date'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    return df

# ==================== DATABASE SETUP ====================
def create_database(df):
    """Create SQLite database and load data"""
    conn = sqlite3.connect('ecommerce_analytics.db')
    
    # Create tables
    df.to_sql('orders', conn, if_exists='replace', index=False)
    
    # Create customer summary table
    customer_summary = df.groupby('customer_id').agg({
        'order_id': 'count',
        'total_amount': 'sum',
        'order_date': 'max'
    }).reset_index()
    customer_summary.columns = ['customer_id', 'total_orders', 'lifetime_value', 'last_order_date']
    customer_summary.to_sql('customers', conn, if_exists='replace', index=False)
    
    conn.close()
    print("✓ Database created successfully!")
    return conn

# ==================== SQL ANALYTICS ====================
def run_sql_analytics():
    """Perform SQL-based analytics"""
    conn = sqlite3.connect('ecommerce_analytics.db')
    
    queries = {
        'top_customers': """
            SELECT customer_id, lifetime_value, total_orders
            FROM customers
            ORDER BY lifetime_value DESC
            LIMIT 10
        """,
        
        'category_performance': """
            SELECT 
                product_category,
                COUNT(*) as order_count,
                SUM(total_amount) as revenue,
                AVG(total_amount) as avg_order_value,
                SUM(quantity) as units_sold
            FROM orders
            GROUP BY product_category
            ORDER BY revenue DESC
        """,
        
        'monthly_trends': """
            SELECT 
                year,
                month,
                COUNT(*) as orders,
                SUM(total_amount) as revenue,
                AVG(total_amount) as avg_value
            FROM orders
            GROUP BY year, month
            ORDER BY year, month
        """,
        
        'regional_analysis': """
            SELECT 
                region,
                COUNT(*) as orders,
                SUM(total_amount) as revenue,
                COUNT(DISTINCT customer_id) as unique_customers
            FROM orders
            GROUP BY region
            ORDER BY revenue DESC
        """
    }
    
    results = {}
    for name, query in queries.items():
        results[name] = pd.read_sql_query(query, conn)
        print(f"\n{name.upper().replace('_', ' ')}:")
        print(results[name].head())
    
    conn.close()
    return results

# ==================== EXPLORATORY DATA ANALYSIS ====================
def perform_eda(df):
    """Comprehensive Exploratory Data Analysis"""
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    # Basic statistics
    print("\nDataset Shape:", df.shape)
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nDescriptive Statistics:\n", df.describe())
    
    # Create visualizations
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('E-Commerce Sales Analytics - EDA Dashboard', fontsize=16, fontweight='bold')
    
    # 1. Revenue by Category
    category_revenue = df.groupby('product_category')['total_amount'].sum().sort_values(ascending=False)
    axes[0, 0].bar(category_revenue.index, category_revenue.values, color='steelblue')
    axes[0, 0].set_title('Revenue by Product Category')
    axes[0, 0].set_xlabel('Category')
    axes[0, 0].set_ylabel('Revenue ($)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. Monthly Sales Trend
    monthly = df.groupby(['year', 'month'])['total_amount'].sum().reset_index()
    monthly['period'] = monthly['year'].astype(str) + '-' + monthly['month'].astype(str).str.zfill(2)
    axes[0, 1].plot(range(len(monthly)), monthly['total_amount'], marker='o', linewidth=2, color='green')
    axes[0, 1].set_title('Monthly Revenue Trend')
    axes[0, 1].set_xlabel('Month')
    axes[0, 1].set_ylabel('Revenue ($)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Customer Segment Distribution
    segment_counts = df['customer_segment'].value_counts()
    axes[0, 2].pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%', 
                   colors=['gold', 'lightblue', 'lightcoral'])
    axes[0, 2].set_title('Customer Segment Distribution')
    
    # 4. Regional Performance
    regional = df.groupby('region')['total_amount'].sum().sort_values()
    axes[1, 0].barh(regional.index, regional.values, color='coral')
    axes[1, 0].set_title('Revenue by Region')
    axes[1, 0].set_xlabel('Revenue ($)')
    
    # 5. Payment Method Usage
    payment = df['payment_method'].value_counts()
    axes[1, 1].bar(payment.index, payment.values, color='purple', alpha=0.7)
    axes[1, 1].set_title('Payment Method Distribution')
    axes[1, 1].set_xlabel('Payment Method')
    axes[1, 1].set_ylabel('Number of Orders')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    # 6. Discount Impact
    discount_revenue = df.groupby('discount_percent')['total_amount'].mean()
    axes[1, 2].plot(discount_revenue.index, discount_revenue.values, marker='s', 
                    linewidth=2, markersize=8, color='red')
    axes[1, 2].set_title('Average Order Value vs Discount')
    axes[1, 2].set_xlabel('Discount %')
    axes[1, 2].set_ylabel('Avg Order Value ($)')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('eda_dashboard.png', dpi=300, bbox_inches='tight')
    print("\n✓ EDA Dashboard saved as 'eda_dashboard.png'")
    
    return fig

# ==================== CUSTOMER SEGMENTATION ====================
def customer_segmentation(df):
    """Perform RFM analysis and K-means clustering"""
    print("\n" + "="*60)
    print("CUSTOMER SEGMENTATION ANALYSIS")
    print("="*60)
    
    # Calculate RFM metrics
    snapshot_date = df['order_date'].max() + timedelta(days=1)
    
    rfm = df.groupby('customer_id').agg({
        'order_date': lambda x: (snapshot_date - x.max()).days,
        'order_id': 'count',
        'total_amount': 'sum'
    }).reset_index()
    
    rfm.columns = ['customer_id', 'recency', 'frequency', 'monetary']
    
    # Normalize features
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[['recency', 'frequency', 'monetary']])
    
    # K-means clustering
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    rfm['cluster'] = kmeans.fit_predict(rfm_scaled)
    
    # Analyze clusters
    cluster_summary = rfm.groupby('cluster').agg({
        'recency': 'mean',
        'frequency': 'mean',
        'monetary': 'mean',
        'customer_id': 'count'
    }).round(2)
    cluster_summary.columns = ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary', 'Customer_Count']
    
    print("\nCluster Summary:")
    print(cluster_summary)
    
    # Visualize clusters
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    scatter = axes[0].scatter(rfm['frequency'], rfm['monetary'], 
                             c=rfm['cluster'], cmap='viridis', alpha=0.6, s=50)
    axes[0].set_xlabel('Frequency (Number of Orders)')
    axes[0].set_ylabel('Monetary (Total Spend $)')
    axes[0].set_title('Customer Segmentation - Frequency vs Monetary')
    plt.colorbar(scatter, ax=axes[0], label='Cluster')
    
    cluster_counts = rfm['cluster'].value_counts().sort_index()
    axes[1].bar(cluster_counts.index, cluster_counts.values, color='teal', alpha=0.7)
    axes[1].set_xlabel('Cluster')
    axes[1].set_ylabel('Number of Customers')
    axes[1].set_title('Customer Distribution Across Clusters')
    
    plt.tight_layout()
    plt.savefig('customer_segmentation.png', dpi=300, bbox_inches='tight')
    print("✓ Segmentation analysis saved as 'customer_segmentation.png'")
    
    return rfm

# ==================== PREDICTIVE MODELING ====================
def build_revenue_predictor(df):
    """Build machine learning model to predict order revenue"""
    print("\n" + "="*60)
    print("PREDICTIVE MODELING - REVENUE FORECASTING")
    print("="*60)
    
    # Feature engineering
    features = df[['product_price', 'quantity', 'discount_percent', 'shipping_cost', 
                   'customer_age', 'month', 'quarter', 'is_weekend']].copy()
    
    # Add category encoding
    category_encoded = pd.get_dummies(df['product_category'], prefix='category')
    segment_encoded = pd.get_dummies(df['customer_segment'], prefix='segment')
    region_encoded = pd.get_dummies(df['region'], prefix='region')
    
    features = pd.concat([features, category_encoded, segment_encoded, region_encoded], axis=1)
    target = df['total_amount']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Evaluation
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nModel Performance:")
    print(f"  RMSE: ${rmse:.2f}")
    print(f"  R² Score: {r2:.4f}")
    print(f"  Mean Absolute Error: ${np.mean(np.abs(y_test - y_pred)):.2f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': features.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).head(10)
    
    print("\nTop 10 Important Features:")
    print(feature_importance)
    
    # Visualize predictions
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Actual vs Predicted
    axes[0].scatter(y_test, y_pred, alpha=0.5, s=20)
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                 'r--', lw=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual Revenue ($)')
    axes[0].set_ylabel('Predicted Revenue ($)')
    axes[0].set_title(f'Revenue Prediction (R² = {r2:.3f})')
    axes[0].legend()
    
    # Feature importance
    top_features = feature_importance.head(8)
    axes[1].barh(top_features['feature'], top_features['importance'], color='forestgreen')
    axes[1].set_xlabel('Importance Score')
    axes[1].set_title('Top 8 Feature Importances')
    axes[1].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig('predictive_model.png', dpi=300, bbox_inches='tight')
    print("✓ Model results saved as 'predictive_model.png'")
    
    return model, feature_importance

# ==================== MAIN EXECUTION ====================
def main():
    """Execute complete analytics pipeline"""
    print("\n" + "="*60)
    print("E-COMMERCE SALES ANALYTICS PLATFORM")
    print("Comprehensive End-to-End Data Analytics Project")
    print("="*60)
    
    # Step 1: Generate data
    print("\n[1/6] Generating synthetic e-commerce data...")
    df = generate_ecommerce_data(10000)
    df.to_csv('ecommerce_data.csv', index=False)
    print(f"✓ Generated {len(df)} records")
    
    # Step 2: Create database
    print("\n[2/6] Setting up database...")
    create_database(df)
    
    # Step 3: SQL Analytics
    print("\n[3/6] Running SQL analytics...")
    sql_results = run_sql_analytics()
    
    # Step 4: EDA
    print("\n[4/6] Performing exploratory data analysis...")
    perform_eda(df)
    
    # Step 5: Customer Segmentation
    print("\n[5/6] Performing customer segmentation...")
    rfm = customer_segmentation(df)
    rfm.to_csv('customer_segments.csv', index=False)
    
    # Step 6: Predictive Modeling
    print("\n[6/6] Building predictive model...")
    model, importance = build_revenue_predictor(df)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("\nGenerated Files:")
    print("  1. ecommerce_data.csv - Raw data")
    print("  2. ecommerce_analytics.db - SQLite database")
    print("  3. customer_segments.csv - RFM analysis")
    print("  4. eda_dashboard.png - EDA visualizations")
    print("  5. customer_segmentation.png - Clustering results")
    print("  6. predictive_model.png - ML model performance")
    print("\n" + "="*60)

if __name__ == "__main__":
    main()