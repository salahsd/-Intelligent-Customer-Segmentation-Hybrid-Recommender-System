# 🧠 Intelligent Customer Segmentation & Hybrid Recommender System

![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-00a393.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B.svg)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791.svg)
![Redis](https://img.shields.io/badge/Redis-7-dc382d.svg)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED.svg)

A professional, end-to-end Machine Learning Operations (MLOps) pipeline built on the **Olist Brazilian E-Commerce dataset**. This project features an automated ETL process, customer segmentation using K-Means clustering, and a hybrid recommendation engine served via a high-performance REST API and an interactive Premium Dashboard.

*[اقرأ هذا باللغة العربية](README_AR.md)*

---

## 🚀 Features

*   **Automated ETL Pipeline:** Cleans, validates, and loads 9 raw datasets into a structured PostgreSQL relational database.
*   **Customer Segmentation (K-Means):** Groups customers based on RFM (Recency, Frequency, Monetary) analysis and behavioral features. Automatically evaluates models using Elbow and Silhouette methods.
*   **Hybrid Recommendation Engine:** Combines Collaborative Filtering, Content-Based Filtering, and Popularity fallbacks. Recommendation strategies are dynamically weighted based on the user's specific segment.
*   **High-Performance API (FastAPI):** Serves recommendations and segment data with sub-millisecond response times using **Redis** for caching.
*   **Premium Interactive Dashboard (Streamlit):** Offers a modern, dark-themed UI to explore KPIs, visualize 3D customer segments, analyze sales trends, and inspect individual customer profiles and real-time recommendations.
*   **Fully Containerized:** Easy deployment using `docker-compose` for the Database, Cache, API, and Dashboard.

---

## 🏗️ Architecture

1.  **Data Layer:** PostgreSQL (Relational Data), Redis (In-Memory Cache).
2.  **Processing Pipeline:** Python (`pandas`, `scikit-learn`, `SQLAlchemy`).
3.  **Serving Layer:** FastAPI (`uvicorn`, `pydantic`).
4.  **Presentation Layer:** Streamlit (`plotly`).

---

## 📁 Project Structure

```text
Ecommerce_Project1.1/
├── data/
│   ├── raw/                  # Raw Olist CSV datasets
│   └── processed/            # Generated features & evaluation metrics
├── docker/
│   ├── init.sql              # Database schema initialization
│   ├── Dockerfile.api        # FastAPI container setup
│   └── Dockerfile.dashboard  # Streamlit container setup
├── models/                   # Serialized ML models (.joblib)
├── notebooks/                # Jupyter Notebooks for EDA & Analysis
│   ├── 01_data_exploration.ipynb
│   ├── 02_rfm_analysis.ipynb
│   └── 03_segmentation_insights.ipynb
├── scripts/
│   └── run_full_pipeline.py  # Main entry point to run the entire ML pipeline
├── src/
│   ├── api/                  # FastAPI application & endpoints
│   ├── dashboard/            # Premium Streamlit dashboard application
│   ├── etl/                  # Extract, Transform, Load scripts
│   ├── features/             # Feature engineering (RFM & Product features)
│   ├── models/               # ML models (Clustering, Collaborative, Content-based)
│   ├── utils/                # DB connections, Redis client, Logging
│   └── config.py             # Centralized configuration (Pydantic Settings)
├── tests/                    # Pytest test suite
├── docker-compose.yml        # Orchestration of all services
├── requirements.txt          # Python dependencies
└── .env.example              # Environment variables template
```

---

## ⚙️ How to Run

### Method 1: Using Docker (Recommended)

1.  **Clone the repository and navigate to the project directory.**
2.  **Set up environment variables:**
    ```bash
    cp .env.example .env
    # Adjust variables if necessary
    ```
3.  **Start all services (PostgreSQL, Redis, API, Dashboard):**
    ```bash
    docker-compose up -d
    ```
4.  **Run the ML Pipeline** (Extracts data, trains models, and saves results):
    ```bash
    # Run this inside your local environment or within a container
    python -m scripts.run_full_pipeline
    ```
5.  **Access the applications:**
    *   **API Documentation (Swagger UI):** [http://localhost:8000/docs](http://localhost:8000/docs)
    *   **Premium Dashboard:** [http://localhost:8501](http://localhost:8501)

### Method 2: Local Setup (Without Docker)

1.  Ensure **PostgreSQL** and **Redis** are installed and running locally.
2.  Create a virtual environment and install dependencies:
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    ```
3.  Configure your `.env` file with your local database credentials.
4.  Run the pipeline:
    ```bash
    python -m scripts.run_full_pipeline
    ```
5.  Start the API:
    ```bash
    uvicorn src.api.main:app --reload --port 8000
    ```
6.  Start the Dashboard:
    ```bash
    python -m streamlit run src/dashboard/app.py --server.port 8501
    ```

---

## 📊 Exploratory Data Analysis (EDA)

Check the `notebooks/` directory for detailed analysis:
*   `01_data_exploration.ipynb`: Raw data overview and cleaning.
*   `02_rfm_analysis.ipynb`: Customer value analysis.
*   `03_segmentation_insights.ipynb`: Deep dive into K-Means clusters and business actionable insights.

---

## 🛠️ API Endpoints

*   `GET /health`: System health check.
*   `GET /api/v1/segments`: Returns summary statistics for all customer segments.
*   `GET /api/v1/customers/{customer_id}/segment`: Get the specific segment for a customer.
*   `GET /api/v1/customers/{customer_id}/recommendations?top_n=10`: Get personalized product recommendations utilizing the hybrid engine.

---

## 📝 License

This project is licensed under the MIT License. The dataset used is the publicly available Olist Store dataset from Kaggle.
