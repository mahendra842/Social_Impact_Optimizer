# Data-Driven Optimisation of a Social Program (DDOSP)

## Project Overview
This platform provides a modular solution for analyzing and optimizing social programs, specifically focusing on Indian education data patterns (inspired by ASER and UDISE+). It identifies high-impact interventions per rupee spent using rigorous statistical methods and recommends budget reallocations to maximize outcomes.

## Architecture
1.  **Data Layer**: Synthetic data generation mimicking ASER/UDISE+ patterns, including district-level and school-level metrics.
2.  **Analytics Layer**:
    *   **Preprocessing**: Data cleaning and feature engineering.
    *   **EDA**: Exploratory data analysis of learning outcomes and intervention coverage.
    *   **Statistical Engine**: Implementation of Regression, Difference-in-Differences (DiD), and Causal Inference.
3.  **Optimization Layer**:
    *   **Impact Simulation**: Estimating the effect of varying intervention intensity.
    *   **Budget Reallocator**: Linear programming or heuristic-based optimization to maximize total impact under a fixed budget.
4.  **Presentation Layer**:
    *   **Streamlit Dashboard**: Interactive visualizations of impact, ROI, and recommended budget shifts.
    *   **Executive Report**: Automated generation of summary findings.

## Key Statistical Methods
- **Regression Analysis**: To identify correlations between interventions and outcomes.
- **Difference-in-Differences (DiD)**: To estimate causal impact by comparing treated vs. control groups over time.
- **Effect Size Estimation**: Using Cohen's d or similar metrics to quantify intervention strength.
- **Confidence Intervals**: To represent uncertainty in impact estimates.

## Directory Structure
```
/home/ubuntu/social_program_optimization/
├── data/
│   ├── raw/           # Synthetic raw data
│   └── processed/     # Cleaned data for modeling
├── src/
│   ├── analytics/     # Statistical evaluation modules
│   ├── optimization/  # Budget reallocation logic
│   └── dashboard/     # Streamlit app
├── models/            # Saved statistical models
├── notebooks/         # Exploratory notebooks
└── reports/           # Generated executive summaries
```
