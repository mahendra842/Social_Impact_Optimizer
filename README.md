# Data-Driven Optimisation of a Social Program (DDOSP)

## 📌 Project Overview
This platform provides a modular, production-grade enterprise solution for analyzing and optimizing social development programs. Specifically focused on Indian education data patterns (inspired by ASER and UDISE+), the engine identifies high-impact interventions per rupee spent using rigorous statistical methods and applies resource allocation constraints to maximize student outcomes under strict budgetary bounds.

---

## 🌐 Platform Access Links
Once the application layer is initialized locally, the presentation layer and interactive web dashboards are exposed on the following endpoints:
* **Local Dashboard URL:** [http://localhost:8501](http://localhost:8501)
* **Network Dashboard URL:** [http://10.219.155.55:8501](http://10.219.155.55:8501) *(For multi-device localized testing on the same network)*

---

## 🏗️ System Architecture
The platform is decoupled into four highly distinct functional layers to ensure modularity and ease of maintainability:

1. **Data Ingestion Layer**: Automates synthetic data generation pipelines mimicking macro-level ASER/UDISE+ matrices, capturing multi-dimensional district and school-level operational metrics.
2. **Analytics & Inference Layer**:
    * **Preprocessing & ETLE**: Automated data scrubbing, normalization, and localized feature engineering (`data_processor.py`).
    * **Exploratory Data Analysis (EDA)**: Profiling statistical trends across learning competencies and regional intervention coverage metrics.
    * **Statistical Engine**: Executes multi-variable Ordinary Least Squares (OLS) regression models, Difference-in-Differences (DiD) causal inference, and uncertainty mitigation algorithms (`stats_engine.py`).
3. **Resource Optimization Layer**:
    * **Impact Simulation**: Predictive modeling to calculate dynamic coefficients mapping intervention scaling intensities to output parameters (`data_generator.py`).
    * **Budget Reallocator**: Linear programming and algorithmic optimization heuristics engineered to extract maximum global systemic impact under immutable budget constraints (`budget_allocator.py`).
4. **Presentation & Reporting Layer**:
    * **Streamlit Dashboard**: A reactive web interface showcasing ROI visualizations, predictive toggles, and multi-scenario allocation delta graphs (`app.py`).
    * **Executive Report Engine**: Dynamically compiles deep analytical insights into stakeholder-ready summaries (`report_generator.py`).

---

## 🔬 Core Statistical & Mathematical Frameworks
- **Multivariate Regression**: Quantifies isolated correlations between systemic input variables and core education metrics.
- **Difference-in-Differences (DiD)**: Mimics quasi-experimental controls to extract true causal impacts by tracking variations across treatment and control cohorts over time.
- **Effect Size (Cohen's $d$)**: Normalizes the strength of diverse interventions into uniform scalar metrics to evaluate raw efficacy independent of metric scales.
- **Confidence Intervals**: Calculates robust statistical boundaries around optimization variables to properly represent model uncertainty to policymakers.

---

## 📂 Directory Topology
```text
C:\Users\acer\Downloads\Data-Driven Optimization Platform for Social Program Impact Analysis\
├── analytics/             # Statistical evaluation modules & core ETLE packages
│   ├── data_processor.py
│   ├── data_generator.py
│   ├── report_generator.py
│   └── stats_engine.py
├── optimization/          # Resource optimization & budget constraint algorithms
│   └── budget_allocator.py
├── social_program_optimization/
│   └── data/
│       ├── raw/           # Synthetic raw datasets (e.g., education_data.csv)
│       └── processed/     # Cleaned data optimized for mathematical modeling
├── app.py                 # Primary entry point for the Streamlit dashboard app
├── README.md              # System operating documentation
├── Executive_Report...md  # Markdown document logging analytical conclusions
└── Executive_Report...pdf # Automated PDF compile of findings for leadership review
