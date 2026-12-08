# Week 1 — Market Research, Data Consolidation & EDA

## Overview

Before building predictive models, we need a clean, unified dataset and a clear understanding of the local retail environment. In this first sprint, we investigate the Czech grocery market, audit and join multiple raw operational tables into a single consolidated `.parquet` dataset, and perform Exploratory Data Analysis (EDA) to uncover demand patterns and anomalies across the fruit and vegetable department.

> **Data Confidentiality Notice:** Raw operational tables, processed `.parquet` files, and proprietary store or article identifiers are excluded from this repository in accordance with data privacy guidelines.

## Sprint Structure

### Part 1: Czech Market Research
* **Competitive Landscape:** Outlined Kaufland's market standing relative to major grocery competitors in the Czech Republic.
* **Regulatory & Operational Context:** Identified key operational and legal differences compared to the German retail market (e.g., Sunday trading rules and pricing dynamics).
* **Public Holidays & Store Closures:** Documented Czech public holidays governed by mandatory retail closure laws for large-format stores ($>200\,\text{m}^2$) and their pre-holiday stockpiling effects.
* **Cultural & Seasonal Demand Drivers:** Highlighted local traditions and seasonal habits (such as Christmas carp/potato-salad ingredients, Easter, summer preserving/grilling, and autumn harvest peaks) that drive surges in fresh produce demand.

### Part 2: Data Understanding & Preparation
* **Schema & Relational Mapping:** Audited raw transactional and master-data tables (sales, articles, stores...) to resolve primary keys and temporal intervals.
* **Cleaning & Consolidation:** Handled missing values, unit distinctions (weight-based `KG` vs. piece-based `ST`), closed-day timestamps, and join logic—documenting and justifying each preprocessing choice in Markdown.
* **Deliverable:** Saved a single, analysis-ready consolidated `.parquet` dataset locally to serve as the unified data source for Weeks 2 through 5.

### Part 3: EDA & Visualizations
* **Pattern Discovery:** Investigated seasonality, day-of-week cycles, article-level volume and price differences, promotional uplift, and store-level variations.
* **Visualizations:** Built clear, properly labeled and scaled visual summaries (`matplotlib` / `seaborn`) to communicate key retail insights.

## Tools & Output
* **Tools:** Python, `pandas`, `numpy`, `matplotlib`, `seaborn`
* **Local Output Artifact:** `consolidated_data.parquet` (ignored in version control; consumed by `week_2`–`week_5`)