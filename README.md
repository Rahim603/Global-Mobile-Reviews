# Mobile Product Segmentation and Recommendation System

## Project Overview

The **Mobile Product Segmentation and Recommendation System** is an e-commerce analytics and machine learning project built using Python. It focuses on transforming structured mobile product and user-related data into useful insights through data preprocessing, exploratory data analysis, clustering, and similarity-based product recommendations.

The project uses mobile product information such as specifications, prices, ratings, and other available structured attributes to identify groups of similar products or users. It also aims to recommend mobile products that are similar to a product selected by the user.

## Problem Statement

The smartphone industry generates large volumes of structured data, including product specifications, pricing, ratings, and user-related information. This data can be difficult to analyze when it is unorganized.

This project addresses that challenge by cleaning and preparing the data, exploring trends and relationships, applying clustering to identify meaningful product or user segments, and developing a recommendation system based on structured product features.

The resulting analysis is intended to help understand market segments such as premium, mid-range, and budget categories, and support data-driven decisions.

## Objectives

- Load the mobile reviews dataset from CSV into a Pandas DataFrame.
- Clean the data by handling missing values and duplicate records.
- Convert data types and prepare relevant features.
- Perform exploratory data analysis (EDA) to identify trends and patterns.
- Encode categorical variables and scale numerical features where appropriate.
- Apply K-Means clustering to segment products or users.
- Interpret clusters and generate business insights.
- Build a similarity-based product recommendation system.
- Develop an interactive Streamlit application for visualizations and recommendations.

## Project Workflow

### 1. Data Collection
- Import the dataset in CSV format.
- Load it into Python using Pandas.
- Inspect the dataset structure, columns, and data types.

### 2. Data Preprocessing
- Handle missing values.
- Remove duplicate records.
- Convert columns to suitable data types.
- Select relevant features such as price, ratings, and product specifications.
- Encode categorical variables such as brand, country, and model when present.
- Standardize or scale numerical features where appropriate.

### 3. Exploratory Data Analysis (EDA)
- Examine product distribution across brands and countries.
- Identify top-rated and low-rated products.
- Explore relationships between price, ratings, and specifications.
- Review statistical summaries, patterns, trends, and correlations.

### 4. Clustering and Segmentation
- Apply the K-Means clustering algorithm.
- Explore a four-cluster solution as an example, then interpret the selected number of clusters appropriately.
- Group similar products or users.
- Analyze segments such as premium, mid-range, and budget where supported by the data.
- Visualize cluster patterns.

### 5. Product Recommendation System
- Use relevant structured product features, such as price, ratings, and specifications.
- Calculate similarity using cosine similarity or suitable distance metrics.
- Recommend products similar to a user-selected product.
- Review whether the recommendations are relevant.

### 6. Application and Visualization
- Build an interactive application using Streamlit.
- Create visualizations with Plotly, Seaborn, and/or Matplotlib.
- Present cluster insights and product segments.
- Provide an interface for product recommendations.

### 7. Insights and Reporting
Generate insights relating to:
- Product segmentation and cluster-wise patterns.
- High-performing and low-performing products.
- Price-versus-performance trends.
- Customer preference patterns, where supported by the available data.

## Technologies and Skills

- **Programming:** Python
- **Data handling:** Pandas, CSV
- **Numerical processing:** NumPy
- **Machine learning:** Scikit-learn, K-Means clustering
- **Recommendation techniques:** Cosine similarity and distance metrics
- **Visualization:** Plotly, Seaborn, Matplotlib
- **Application development:** Streamlit

The project brief also identifies collaborative filtering basics as a learning area.

## Expected Results

The project aims to produce:

- A cleaned and preprocessed dataset.
- A structured dataset with selected and transformed features.
- Product or user segments identified through clustering.
- Cluster-wise analysis and business insights.
- A similarity-based product recommendation system.
- Relevant product recommendations.
- An interactive Streamlit application for visualizations and recommendations.
- An end-to-end data analytics and machine learning workflow.

## Project Deliverables

- Raw CSV dataset.
- Cleaned and preprocessed dataset.
- Python code for preprocessing and feature engineering.
- K-Means clustering implementation.
- Cluster analysis report with insights.
- Recommendation-system implementation and recommendation code.
- Data visualizations.
- Streamlit application combining clustering and recommendations.
- EDA report.
- Final project documentation.

## Evaluation Criteria

The project will be assessed on:

- Correct CSV loading and data preprocessing.
- Handling of missing values and duplicates.
- Quality of exploratory data analysis.
- Appropriate feature selection, encoding, and scaling.
- Correct K-Means implementation and cluster selection.
- Clear cluster interpretation and business insights.
- Effective visualization of patterns and clusters.
- Correct implementation and relevance of recommendations.
- Integration of clustering and recommendation logic.
- Streamlit application functionality and user interface.
- Clean, readable, modular Python code.
- Clear and actionable reporting.

## Suggested Repository Structure

```text
Mobile-Product-Segmentation-and-Recommendation/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_clustering.ipynb
│   └── 04_recommendation_system.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── clustering.py
│   └── recommendation.py
│
├── app.py
├── requirements.txt
└── README.md
```

This is a suggested structure. Adjust the folders and filenames to match the files actually present in your repository.

## Running the Application

1. Clone or download this repository.
2. Install the required Python packages listed in `requirements.txt`.
3. Place the dataset in the appropriate data folder.
4. Run the preprocessing, analysis, and model code in the order used by the project.
5. Start the Streamlit application:

```bash
streamlit run app.py
```

## Dataset

**Dataset name in the project brief:** Global Mobile Reviews Dataset.

The project brief identifies the dataset by name but does not provide a direct downloadable URL in the document. Add the verified dataset source or link here when available.

## Domain

E-Commerce Analytics and Intelligent Product Recommendation Systems.

## Project Timeline

The project brief specifies completion and submission within 10 days from the assigned date.

---

*Note: This README describes the project scope and intended workflow from the supplied project statement. Update the implementation details, dataset source, screenshots, findings, and results after confirming what has actually been completed.*
