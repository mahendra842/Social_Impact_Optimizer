import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

class DataProcessor:
    def __init__(self, raw_data_path):
        # To this:
        self.raw_data_path = 'social_program_optimization/data/raw/education_data.csv'
        self.df = None

    def load_data(self):
        self.df = pd.read_csv(self.raw_data_path)
        print("Data loaded successfully.")
        return self.df

    def preprocess_data(self):
        if self.df is None:
            self.load_data()
        
        # Handle missing values (example: fill with mean or median)
        for col in ['Learning_Score', 'Attendance_Rate', 'Remedial_Coverage', 'Teacher_Training_Coverage', 'Infra_Score', 'MDM_Quality']:
            if self.df[col].isnull().any():
                self.df[col] = self.df[col].fillna(self.df[col].mean())
        
        # Feature Engineering (example: per capita budget spent)
        self.df['Budget_Per_Student'] = self.df['Budget_Spent'] / 100 # Assuming 100 students per district for simplicity
        
        print("Data preprocessed.")
        return self.df

    def run_eda(self, output_dir="/home/ubuntu/social_program_optimization/reports/eda"):
        if self.df is None:
            self.preprocess_data()
            
        os.makedirs(output_dir, exist_ok=True)
        
        print("Running EDA...")
        
        # Basic statistics
        st.write("### Descriptive Statistics")
        st.write(self.df.describe())

        # Correlation Matrix
        st.write("### Correlation Matrix")
        corr_matrix = self.df.corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
        plt.title("Correlation Matrix")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "correlation_matrix.png"))
        st.pyplot(fig)
        plt.close(fig)

        # Distribution of Learning Score
        st.write("### Distribution of Learning Score")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.histplot(self.df['Learning_Score'], kde=True, ax=ax)
        plt.title("Distribution of Learning Score")
        plt.xlabel("Learning Score")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "learning_score_distribution.png"))
        st.pyplot(fig)
        plt.close(fig)

        # Intervention vs. Learning Score
        st.write("### Intervention vs. Learning Score")
        for intervention in ['Remedial_Coverage', 'Teacher_Training_Coverage', 'Infra_Score', 'MDM_Quality']:
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.scatterplot(x=self.df[intervention], y=self.df['Learning_Score'], ax=ax)
            plt.title(f"{intervention} vs. Learning Score")
            plt.xlabel(intervention)
            plt.ylabel("Learning Score")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f"{intervention}_vs_learning_score.png"))
            st.pyplot(fig)
            plt.close(fig)

        print(f"EDA completed. Plots saved to {output_dir}")

if __name__ == "__main__":
    processor = DataProcessor("/home/ubuntu/social_program_optimization/data/raw/education_data.csv")
    processed_df = processor.preprocess_data()
    print("Processed Data Head:")
    print(processed_df.head())
    # To run EDA, you would typically call it from the Streamlit app or a separate reporting script
    # processor.run_eda()
