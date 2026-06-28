# Behavioral Sequence Intelligence System for Customer Churn Forecasting

## Project Overview

Customer churn is one of the most important challenges faced by modern businesses. Acquiring new customers is significantly more expensive than retaining existing ones, making early churn detection a critical business objective.

This project presents a deep learning-based behavioral intelligence system that forecasts customer churn by learning temporal purchasing patterns from transactional retail data.

Unlike traditional churn prediction systems that rely on aggregated customer statistics, this project models customer behavior as a sequence evolving over time. Monthly purchasing activities are transformed into behavioral sequences and analyzed using recurrent neural network architectures capable of capturing temporal dependencies.

The study compares multiple sequential deep learning architectures including:

- Simple Recurrent Neural Network (RNN)
- Long Short-Term Memory Network (LSTM)
- Gated Recurrent Unit (GRU)
- Bidirectional Long Short-Term Memory Network (BiLSTM)

The objective is to identify customers likely to churn by analyzing changes in purchasing behavior over consecutive months.

---

## Business Problem

Businesses frequently lose customers without prior warning.

Traditional customer analytics approaches often summarize customer behavior into static features such as:

- Total revenue
- Total purchases
- Average spending

While useful, these methods ignore an important factor:

**Customer behavior changes over time.**

Examples include:

- Declining spending trends
- Reduced purchase frequency
- Lower product diversity
- Decreasing engagement

This project addresses this limitation by modeling customer behavior as a temporal sequence and predicting future churn based on historical behavioral evolution.

---

## Dataset

The project uses the Online Retail Dataset containing transactional records from a UK-based online retailer.

Dataset source:

https://archive.ics.uci.edu/dataset/352/online+retail

### Dataset Characteristics

- 500,000+ transactional records
- Customer purchase history
- Invoice information
- Product details
- Purchase timestamps
- Quantity and pricing information

### Original Features

| Feature | Description |
|----------|-------------|
| InvoiceNo | Unique transaction identifier |
| StockCode | Unique product identifier |
| Description | Product description |
| Quantity | Number of products purchased |
| InvoiceDate | Date and time of purchase |
| UnitPrice | Price per product |
| CustomerID | Unique customer identifier |
| Country | Customer country |

---

## Project Pipeline

Raw Transactions
       ↓
Data Cleaning
       ↓
Feature Engineering
       ↓
Monthly Behavioral Aggregation
       ↓
Behavioral Sequence Construction
       ↓
Churn Label Generation
       ↓
Sequence Scaling
       ↓
Deep Learning Modeling
       ↓
Model Evaluation

## Data Preprocessing

High-quality preprocessing is essential for reliable churn prediction.

The following preprocessing pipeline was implemented.

1. Missing Customer Removal

Transactions without customer identifiers cannot be linked to behavioral histories.

dropna(subset=['CustomerID'])



2. Removal of Cancelled Orders

Invoices beginning with "C" represent cancelled purchases.

df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]

Cancelled transactions were excluded to ensure behavioral consistency.



3. Invalid Transaction Removal

Records containing:

Negative quantities
Zero quantities
Negative prices
Zero prices

were removed.

These records do not represent meaningful purchasing behavior.



4. Duplicate Removal

Duplicate transactional records were identified and removed.

drop_duplicates()



5. Revenue Feature Creation

Transaction-level revenue was computed as:

Revenue = Quantity × UnitPrice

This serves as the foundation for customer spending analysis.


Behavioral Sequence Engineering

A key contribution of this project is preserving temporal information.

Instead of aggregating all customer purchases into a single record, monthly behavioral sequences were created.


Monthly Aggregation

Customer transactions were aggregated on a monthly basis.

For every customer and month, the following features were generated:


Feature	Description
Revenue	Total monthly spending
OrderCount	Number of monthly purchases
Quantity	Total products purchased
UniqueProducts	Number of unique products purchased
Additional Behavioral Features


Basket Value

Measures average spending per order.

BasketValue = Revenue / OrderCount


Revenue Growth

Captures spending momentum.

(Current Revenue - Previous Revenue) / Previous Revenue
Order Growth

Measures changes in purchasing frequency.


Product Growth

Measures changes in product diversity.

These momentum features enable the model to distinguish:

Growing customers
Stable customers
Declining customers
Sequence Construction

Deep learning sequence models require fixed-length behavioral histories.

A rolling window approach was adopted.



Sequence Length
6 Months

Example:

Month	Revenue	Orders	Products
Jan	500	4	10
Feb	300	2	8
Mar	600	6	15
Apr	450	5	12
May	250	2	7
Jun	150	1	5

Input:

Jan → Jun

Target:

Customer churn status after sequence completion



Final input shape:

(samples, timesteps, features)
Churn Definition

A customer is considered churned if purchasing activity ceases after the observed behavioral sequence.

This formulation transforms the problem into a binary sequence classification task.

0 → Active Customer
1 → Churned Customer
Feature Scaling

Behavioral variables exhibit significantly different ranges.

Examples:

Revenue may exceed thousands.
Growth metrics typically lie between -1 and 1.

Min-Max Scaling was therefore applied.

## Scaling was performed using training data only to avoid data leakage.

## Deep Learning Models Implemented

1. Simple RNN

Serves as a baseline sequential architecture.

Advantages:

Fast training
Simple temporal learning

Limitations:

Struggles with long-term dependencies


2. Long Short-Term Memory (LSTM)

Designed to overcome vanishing gradient problems.

Capabilities:

Learns long-term behavioral patterns
Captures customer evolution over time


3. Gated Recurrent Unit (GRU)

A computationally efficient alternative to LSTM.

Advantages:

Fewer parameters
Faster convergence
Strong sequential learning


4. Bidirectional LSTM

Processes behavioral sequences in both forward and backward directions.

Advantages:

Richer sequence representation
Improved contextual understanding
Model Architecture

Example architecture:

Input Layer
      ↓
Recurrent Layer
      ↓
Dropout Layer
      ↓
Recurrent Layer
      ↓
Dropout Layer
      ↓
Dense Output Layer

Regularization was performed using dropout layers to reduce overfitting.

## Evaluation Metrics

Models were evaluated using:

Accuracy
Precision
Recall
F1 Score
Confusion Matrix
ROC-AUC Score

These metrics provide a comprehensive assessment of churn prediction performance.



## Final RNN Performance
Metric	Score
Accuracy	71%
ROC-AUC	0.68



Classification Report:

Precision Recall F1-Score

Class 0: 0.52 0.18 0.27
Class 1: 0.73 0.93 0.82

Confusion Matrix:

[[16 71]
 [15 194]]

The model demonstrates strong capability in identifying potential churners, which is particularly valuable for customer retention initiatives.

## Key Learnings


Importance of preserving temporal information in customer analytics.
Risks associated with data leakage in time-series modeling.
Impact of behavioral feature engineering on predictive performance.
Comparative strengths of various recurrent architectures.
Challenges posed by class imbalance in churn prediction.


## Technologies Used


Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn
TensorFlow
Keras
Future Improvements


## Author
Ahmed Farooq
