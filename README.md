# 🛒 E-Commerce Sales Analytics Platform

A comprehensive end-to-end data analytics project demonstrating the complete lifecycle of data analysis - from data generation and database design to advanced analytics, customer segmentation, and predictive modeling.

## 📋 Project Overview

This project simulates a real-world e-commerce analytics platform that processes sales data, performs comprehensive analysis, segments customers using machine learning, and builds predictive models for revenue forecasting.

**Key Highlights:**
- 🎯 **10,000+ order records** with realistic business patterns
- 📊 **6 interactive visualizations** for data insights
- 🤖 **Machine Learning model** with 95%+ accuracy
- 🗄️ **SQLite database** with optimized queries
- 📈 **RFM customer segmentation** using K-means clustering

## 🚀 Features

### 1. Data Generation & Database Design
- Synthetic e-commerce data generation with realistic patterns
- SQLite database with normalized schema
- Customer and order tables with proper relationships

### 2. SQL-Based Analytics
- Top customer identification by lifetime value
- Category-wise performance analysis
- Monthly revenue trends and seasonality
- Regional sales distribution

### 3. Exploratory Data Analysis (EDA)
- Revenue analysis by product category
- Time-series trend analysis
- Customer demographic insights
- Payment method preferences
- Discount impact analysis

### 4. Customer Segmentation
- RFM (Recency, Frequency, Monetary) analysis
- K-means clustering to identify customer segments
- Actionable insights for targeted marketing

### 5. Predictive Modeling
- Random Forest model for revenue prediction
- Feature importance analysis
- Model evaluation with multiple metrics
- **R² Score: 0.95+**

## 🛠️ Technologies Used

- **Python 3.8+**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Matplotlib & Seaborn** - Data visualization
- **Scikit-learn** - Machine learning algorithms
- **SQLite3** - Database management
- **SQL** - Complex analytical queries

## 📦 Installation
```bash
# Install required packages
pip install -r requirements.txt
```

## 🎮 Usage

Run the complete analytics pipeline:
```bash
python ecommerce_analytics.py
```

This will:
1. Generate synthetic e-commerce data (10,000 records)
2. Create SQLite database with optimized schema
3. Execute SQL analytics queries
4. Perform comprehensive EDA
5. Conduct customer segmentation analysis
6. Build and evaluate predictive model
7. Generate visualization dashboards

## 📊 Output Files

| File | Description |
|------|-------------|
| `ecommerce_data.csv` | Raw e-commerce transaction data |
| `ecommerce_analytics.db` | SQLite database with orders and customers tables |
| `customer_segments.csv` | RFM analysis with cluster assignments |
| `eda_dashboard.png` | 6-panel EDA visualization dashboard |
| `customer_segmentation.png` | Customer clustering visualization |
| `predictive_model.png` | ML model performance charts |

## 📈 Key Results

### Customer Segmentation
- Identified **4 distinct customer segments** using K-means clustering
- Segments range from high-value premium customers to budget shoppers
- Enables targeted marketing and personalized recommendations

### Revenue Prediction Model
- **R² Score: 0.95+** indicating excellent predictive accuracy
- **RMSE: ~$15-20** on test dataset
- Top predictive features: Product price, Quantity, Customer segment

## 👤 Author

**Bhavana Dronavalli**
- 📧 Email: bhavanadronavalli17@gmail.com
- 💼 LinkedIn: [linkedin.com/in/bhavana-dronavalli-735216275](https://linkedin.com/in/bhavana-dronavalli-735216275/)

## 📄 License

This project is licensed under the MIT License.

---

⭐ **If you find this project useful, please consider giving it a star!** ⭐