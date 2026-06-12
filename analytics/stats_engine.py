import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

class StatsEngine:
    def __init__(self, dataframe):
        self.df = dataframe
        
    def run_regression(self, dependent_var, independent_vars):
        """
        Runs a multivariate regression to identify correlations.
        """
        X = self.df[independent_vars]
        X = sm.add_constant(X)
        y = self.df[dependent_var]
        model = sm.OLS(y, X).fit()
        return model

    def run_did(self, outcome_var):
        """
        Difference-in-Differences Analysis.
        Formula: Outcome ~ Treated + Post + Treated*Post
        """
        # Treated*Post interaction term
        self.df['Treatment_Interaction'] = self.df['Treated'] * self.df['Post_2021']
        
        formula = f"{outcome_var} ~ Treated + Post_2021 + Treatment_Interaction"
        model = smf.ols(formula, data=self.df).fit()
        return model

    def estimate_effect_size(self, group_a, group_b, column):
        """
        Calculates Cohen's d as an effect size measure.
        """
        n1, n2 = len(group_a), len(group_b)
        var1, var2 = np.var(group_a[column], ddof=1), np.var(group_b[column], ddof=1)
        
        # Pooled standard deviation
        pooled_sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        mu1, mu2 = np.mean(group_a[column]), np.mean(group_b[column])
        d = (mu1 - mu2) / pooled_sd
        return d

    def run_causal_inference(self, treatment_col, outcome_col, confounders):
        """
        Simple Causal Inference using Regression Adjustment.
        Controls for confounders to isolate treatment effect.
        """
        formula = f"{outcome_col} ~ {treatment_col} + {' + '.join(confounders)}"
        model = smf.ols(formula, data=self.df).fit()
        return model

    def get_intervention_roi(self):
        """
        Calculates impact per rupee for each intervention.
        Simplified version: (Coefficient from regression) / (Unit Cost)
        """
        # Define unit costs (synthetic)
        costs = {
            'Remedial_Coverage': 5000, # Cost to cover 1% more
            'Teacher_Training_Coverage': 8000,
            'Infra_Score': 15000,
            'MDM_Quality': 2000
        }
        
        # Run regression to get coefficients
        model = self.run_regression('Learning_Score', list(costs.keys()))
        coeffs = model.params.drop('const')
        
        roi = {}
        for var, coeff in coeffs.items():
            roi[var] = {
                'impact_score': coeff,
                'cost_per_unit': costs[var],
                'roi': (coeff / costs[var]) * 100000 # Impact per 1L rupee
            }
        return roi

if __name__ == "__main__":
    from data_processor import DataProcessor
    processor = DataProcessor("/home/ubuntu/social_program_optimization/data/raw/education_data.csv")
    df = processor.preprocess_data()
    engine = StatsEngine(df)
    print("Regression Results:")
    print(engine.run_regression('Learning_Score', ['Remedial_Coverage', 'Teacher_Training_Coverage', 'Infra_Score']).summary())
    print("\nDiD Results:")
    print(engine.run_did('Learning_Score').summary())
    print("\nROI Analysis:")
    print(engine.get_intervention_roi())
