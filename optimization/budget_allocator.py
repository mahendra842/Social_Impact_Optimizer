import numpy as np
import pandas as pd
from scipy.optimize import minimize

class BudgetAllocator:
    def __init__(self, roi_data, current_budget):
        self.roi_data = roi_data
        self.total_budget = current_budget
        self.interventions = list(roi_data.keys())
        
    def objective(self, allocations):
        """
        Maximize total impact. Since minimize is used, we negate the impact.
        allocations: list of spending on each intervention
        """
        total_impact = 0
        for i, intervention in enumerate(self.interventions):
            # Impact = (Spending / Cost_per_unit) * Impact_per_unit
            impact = (allocations[i] / self.roi_data[intervention]['cost_per_unit']) * self.roi_data[intervention]['impact_score']
            total_impact += impact
        return -total_impact

    def constraint_budget(self, allocations):
        return self.total_budget - sum(allocations)

    def optimize(self, current_allocations=None):
        n = len(self.interventions)
        # Initial guess: equal split
        initial_guess = [self.total_budget / n] * n
        
        # Bounds: Spending on each cannot be negative and shouldn't exceed total budget
        bounds = [(0, self.total_budget) for _ in range(n)]
        
        # Constraint: Sum of allocations = total budget
        cons = {'type': 'eq', 'fun': self.constraint_budget}
        
        result = minimize(self.objective, initial_guess, method='SLSQP', bounds=bounds, constraints=cons)
        
        optimized_allocations = {}
        for i, intervention in enumerate(self.interventions):
            optimized_allocations[intervention] = result.x[i]
            
        return optimized_allocations

    def forecast_impact(self, allocations):
        """
        Forecasts the expected outcome score based on given allocations.
        """
        impact = -self.objective(allocations)
        # Convert impact score back to learning score units (simplified)
        return impact / 100000 # Scaling factor for visualization

if __name__ == "__main__":
    # Example ROI data from stats engine
    roi_example = {
        'Remedial_Coverage': {'impact_score': 15.2, 'cost_per_unit': 5000},
        'Teacher_Training_Coverage': {'impact_score': 8.1, 'cost_per_unit': 8000},
        'Infra_Score': {'impact_score': 3.4, 'cost_per_unit': 15000},
        'MDM_Quality': {'impact_score': 1.2, 'cost_per_unit': 2000}
    }
    allocator = BudgetAllocator(roi_example, current_budget=1000000)
    print("Optimized Allocations:", allocator.optimize())
