import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analytics.stats_engine import StatsEngine
from analytics.data_processor import DataProcessor
from optimization.budget_allocator import BudgetAllocator

def generate_executive_report(output_path="/home/ubuntu/social_program_optimization/reports/Executive_Report.md"):
    df, engine = load_and_process()
    
    # Assume default values for report generation
    target_metric = "Learning_Score"
    total_budget = 5000000

    # Statistical Analysis
    interventions = ["Remedial_Coverage", "Teacher_Training_Coverage", "Infra_Score", "MDM_Quality"]
    model = engine.run_regression(target_metric, interventions)
    coeffs = model.params.drop("const")
    conf_int = model.conf_int().drop("const")
    res_df = pd.DataFrame({
        "Intervention": coeffs.index,
        "Impact Coefficient": coeffs.values,
        "Lower CI (95%)": conf_int[0].values,
        "Upper CI (95%)": conf_int[1].values,
        "P-value": model.pvalues.drop("const").values
    })

    did_model = engine.run_did(target_metric)
    treatment_effect = did_model.params["Treatment_Interaction"]
    treatment_ci = did_model.conf_int().loc["Treatment_Interaction"]

    # Budget Optimization
    roi_data = engine.get_intervention_roi()
    allocator = BudgetAllocator(roi_data, total_budget)
    optimized_allocations = allocator.optimize()
    current_alloc = {k: total_budget / len(optimized_allocations) for k in optimized_allocations.keys()}
    
    current_impact = sum([(current_alloc[k] / roi_data[k]["cost_per_unit"]) * roi_data[k]["impact_score"] for k in optimized_allocations.keys()])
    new_impact = -allocator.objective(list(optimized_allocations.values()))
    improvement = ((new_impact - current_impact) / current_impact) * 100

    # Effect Size
    treated = df[df["Treated"] == 1]
    control = df[df["Treated"] == 0]
    cohens_d = engine.estimate_effect_size(treated, control, target_metric)
    if abs(cohens_d) < 0.2:
        effect_interpretation = "Small effect"
    elif abs(cohens_d) < 0.5:
        effect_interpretation = "Small to medium effect"
    elif abs(cohens_d) < 0.8:
        effect_interpretation = "Medium to large effect"
    else:
        effect_interpretation = "Large effect"

    report_content = f"""
# Executive Report: Data-Driven Optimisation of a Social Program

## 1. Introduction
This report presents a data-driven framework for optimizing social programs, focusing on education interventions in India. By leveraging statistical methods and budget optimization techniques, we aim to identify high-impact interventions and recommend budget reallocations to maximize outcomes per rupee spent.

## 2. Methodology
Our approach involves:
- **Data Collection & Preprocessing**: Utilizing synthetic data inspired by ASER and UDISE+ datasets.
- **Statistical Evaluation**: Employing Multivariate Regression, Difference-in-Differences (DiD), and Causal Inference to assess intervention effectiveness.
- **Budget Optimization**: Developing a model to reallocate budgets for maximum impact.
- **Outcome Forecasting**: Projecting improvements based on optimized allocations.

## 3. Key Findings

### 3.1. Intervention Impact (Multivariate Regression)
Regression analysis reveals the correlation between various interventions and the target outcome (Learning Score).

| Intervention              | Impact Coefficient | Lower CI (95%) | Upper CI (95%) | P-value |
|---------------------------|--------------------|----------------|----------------|---------|
"""
    for index, row in res_df.iterrows():
        report_content += f"| {row['Intervention']} | {row['Impact Coefficient']:.4f} | {row['Lower CI (95%)']:.4f} | {row['Upper CI (95%)']:.4f} | {row['P-value']:.4f} |\n"

    report_content += f"""

### 3.2. Causal Analysis (Difference-in-Differences)
The DiD analysis estimates the causal impact of intensive remedial classes.
- **Causal Effect**: {treatment_effect:.4f} points
- **95% Confidence Interval**: [{treatment_ci[0]:.4f}, {treatment_ci[1]:.4f}]

### 3.3. Effect Size Estimation
- **Cohen's d**: {cohens_d:.4f}
- **Interpretation**: {effect_interpretation}

## 4. Budget Reallocation Strategy

### 4.1. Return on Investment (ROI)
ROI is calculated as the impact per 1 Lakh INR spent.

| Intervention              | Cost per Unit (INR) | Impact Coefficient | ROI (Impact per 1L INR) |
|---------------------------|---------------------|--------------------|-------------------------|
"""
    roi_df = pd.DataFrame({
        "Intervention": list(roi_data.keys()),
        "Cost per Unit (INR)": [roi_data[k]["cost_per_unit"] for k in roi_data.keys()],
        "Impact Coefficient": [roi_data[k]["impact_score"] for k in roi_data.keys()],
        "ROI (Impact per 1L INR)": [roi_data[k]["roi"] for k in roi_data.keys()]
    })
    for index, row in roi_df.iterrows():
        report_content += f"| {row['Intervention']} | {row['Cost per Unit (INR)']} | {row['Impact Coefficient']:.4f} | {row['ROI (Impact per 1L INR)']:.4f} |\n"

    report_content += f"""

### 4.2. Optimized Allocations
Based on a total budget of {total_budget} INR, the recommended allocations are:

| Intervention              | Current Allocation (INR) | Recommended Allocation (INR) | Change (%) |
|---------------------------|--------------------------|------------------------------|------------|
"""
    comparison_df = pd.DataFrame({
        "Intervention": list(optimized_allocations.keys()),
        "Current Allocation (INR)": [current_alloc[k] for k in optimized_allocations.keys()],
        "Recommended Allocation (INR)": list(optimized_allocations.values()),
        "Change (%)": [((optimized_allocations[k] - current_alloc[k]) / current_alloc[k] * 100) for k in optimized_allocations.keys()]
    })
    for index, row in comparison_df.iterrows():
        report_content += f"| {row['Intervention']} | {row['Current Allocation (INR)']:.2f} | {row['Recommended Allocation (INR)']:.2f} | {row['Change (%)']:.2f}% |\n"

    report_content += f"""

### 4.3. Impact Projection
- **Current Impact Score**: {current_impact:.2f}
- **Optimized Impact Score**: {new_impact:.2f}
- **Improvement**: {improvement:.1f}%

## 5. Recommendations
1. **Prioritize High-ROI Interventions**: Shift funding towards interventions with the highest ROI to maximize outcomes.
2. **Scale Proven Programs**: Expand intensive remedial classes, which have demonstrated a significant causal effect on learning scores.
3. **Continuous Monitoring**: Implement real-time data tracking to adjust allocations dynamically based on ongoing performance.

---
*Report generated by Data-Driven Optimisation of a Social Program Platform.*
"""
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report_content)
    print(f"Executive report generated at {output_path}")

def load_and_process():
    processor = DataProcessor("/home/ubuntu/social_program_optimization/data/raw/education_data.csv")
    df = processor.preprocess_data()
    engine = StatsEngine(df)
    return df, engine

if __name__ == "__main__":
    generate_executive_report()
