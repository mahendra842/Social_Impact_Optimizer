import pandas as pd
import numpy as np
import os

def generate_education_data(n_districts=50, n_years=4):
    """
    Generates synthetic education data mimicking UDISE+ and ASER patterns.
    Interventions: 
    1. Remedial Classes (Cost: 500/student)
    2. Teacher Training (Cost: 2000/teacher)
    3. Infrastructure (Library/Smart Class) (Cost: 50000/school)
    4. Mid-day Meal Quality (Cost: 200/student)
    
    Outcomes:
    1. Learning Score (0-100)
    2. Attendance Rate (%)
    """
    np.random.seed(42)
    
    districts = [f"District_{i}" for i in range(n_districts)]
    years = [2020 + i for i in range(n_years)]
    
    data = []
    
    for district in districts:
        # District characteristics
        literacy_base = np.random.uniform(50, 80)
        income_level = np.random.uniform(20000, 100000)
        
        for year in years:
            # Intervention Coverage (0 to 1)
            remedial_coverage = np.random.beta(2, 5) if year < 2022 else np.random.beta(5, 2)
            teacher_training = np.random.beta(3, 3)
            infra_score = np.random.beta(2, 2)
            mdm_quality = np.random.uniform(0.5, 1.0)
            
            # Costs (Synthetic)
            budget_spent = (remedial_coverage * 1000000 + 
                           teacher_training * 500000 + 
                           infra_score * 2000000 + 
                           mdm_quality * 300000)
            
            # Outcome Logic (Causal effects + Noise)
            # Base score influenced by literacy and income
            base_score = 0.4 * literacy_base + 0.1 * (income_level/1000)
            
            # Treatment effects
            # Remedial classes have high impact on scores
            effect_remedial = 15 * remedial_coverage 
            # Teacher training has moderate impact
            effect_teacher = 8 * teacher_training
            # Infra has lower impact on scores but higher on attendance
            effect_infra = 3 * infra_score
            
            noise = np.random.normal(0, 2)
            
            learning_score = base_score + effect_remedial + effect_teacher + effect_infra + noise
            learning_score = np.clip(learning_score, 0, 100)
            
            attendance = 70 + 10 * infra_score + 5 * mdm_quality + np.random.normal(0, 2)
            attendance = np.clip(attendance, 0, 100)
            
            data.append({
                "District": district,
                "Year": year,
                "Literacy_Base": literacy_base,
                "Income_Level": income_level,
                "Remedial_Coverage": remedial_coverage,
                "Teacher_Training_Coverage": teacher_training,
                "Infra_Score": infra_score,
                "MDM_Quality": mdm_quality,
                "Budget_Spent": budget_spent,
                "Learning_Score": learning_score,
                "Attendance_Rate": attendance
            })
            
    df = pd.DataFrame(data)
    
    # Add a "Treated" flag for DiD analysis (e.g., districts that got intensive remedial classes after 2021)
    treated_districts = districts[:n_districts//2]
    df['Treated'] = df['District'].isin(treated_districts).astype(int)
    df['Post_2021'] = (df['Year'] > 2021).astype(int)
    
    # Enhance remedial coverage for treated group post 2021 to simulate intervention
    df.loc[(df['Treated'] == 1) & (df['Post_2021'] == 1), 'Remedial_Coverage'] += 0.3
    df['Remedial_Coverage'] = np.clip(df['Remedial_Coverage'], 0, 1)
    
    # Re-calculate learning score for treated group to show impact
    df.loc[(df['Treated'] == 1) & (df['Post_2021'] == 1), 'Learning_Score'] += 5
    df['Learning_Score'] = np.clip(df['Learning_Score'], 0, 100)

    output_path = "/home/ubuntu/social_program_optimization/data/raw/education_data.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Data generated at {output_path}")
    return df

if __name__ == "__main__":
    generate_education_data()
