import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
from scipy.stats import skew
import os

class FatigueDataPipeline:
    """
    [Requirement IV] OOP structure separating logic for:
    Ingestion, Cleaning, Analysis, and Visualization.
    """
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.clean_df = None

    def ingest_data(self):
        """[Module 1] Data Ingestion with Robust Error Handling"""
        try:
            if not os.path.exists(self.file_path):
                raise FileNotFoundError(f"Missing file: {self.file_path}")
            self.df = pd.read_csv(self.file_path)
            print("Status: Ingestion Successful.")
        except Exception as e:
            print(f"Ingestion Error: {e}")

    def clean_and_filter(self):
        """[Module 2] Automated Data Pipeline & Cleaning"""
        try:
            # Handle nulls, duplicates, and correct types [cite: 54, 55, 56]
            data = self.df.drop_duplicates().dropna()
            
            # [Requirement V] Unique Programmatic Filter [cite: 44]
            # Filters for stress levels above the median for a unique data slice
            self.clean_df = data[data.iloc[:, 1] > data.iloc[:, 1].median()].copy()
            
            os.makedirs('data', exist_ok=True)
            self.clean_df.to_csv('data/dataset_cleaned.csv', index=False)
            print("Status: Cleaning & Unique Filtering Successful.")
        except Exception as e:
            print(f"Cleaning Error: {e}")

    def compute_engineering_analytics(self):
        """[Module 3] Engineering Data Analytics using NumPy"""
        if self.clean_df is not None:
            # Mandatory NumPy usage for stress metrics [cite: 51]
            stress_values = self.clean_df.iloc[:, 1].values
            
            stats = {
                "Mean": np.mean(stress_values),
                "Median": np.median(stress_values),
                "StdDev": np.std(stress_values),
                "Variance": np.var(stress_values),
                "Skewness": skew(stress_values) # Distribution Analysis [cite: 59]
            }
            
            # Correlation Analysis [cite: 60]
            correlation = self.clean_df.corr().iloc[0, 1]
            
            # Comparative Analysis: Split into two groups [cite: 61]
            mid = len(stress_values) // 2
            comp_diff = np.mean(stress_values[:mid]) - np.mean(stress_values[mid:])
            
            return stats, correlation, comp_diff

    def generate_visualizations(self):
        """[Module 4] Static (Min 3) and Animated (Min 2) Graphs [cite: 64, 65]"""
        os.makedirs('outputs', exist_ok=True)
        y_data = self.clean_df.iloc[:, 1].values[:50]
        
        # --- STATIC GRAPHS (Min 3) ---
        plt.figure(figsize=(8, 4))
        sns.histplot(self.clean_df.iloc[:, 1], kde=True, color='blue')
        plt.title("Static 1: Stress Distribution Histogram")
        plt.savefig('outputs/static_histogram.png')

        plt.figure(figsize=(8, 4))
        sns.boxplot(x=self.clean_df.iloc[:, 1], color='green')
        plt.title("Static 2: Stress Spread Boxplot")
        plt.savefig('outputs/static_boxplot.png')

        plt.figure(figsize=(8, 4))
        sns.scatterplot(x=self.clean_df.iloc[:, 0], y=self.clean_df.iloc[:, 1])
        plt.title("Static 3: Stress Correlation Scatter")
        plt.savefig('outputs/static_scatter.png')
        plt.close('all')

        # --- ANIMATED GRAPHS (Min 2) ---
        fig1, ax1 = plt.subplots(figsize=(8, 4))
        line, = ax1.plot([], [], 'r-', lw=2)
        ax1.set_xlim(0, len(y_data))
        ax1.set_ylim(np.min(y_data), np.max(y_data))
        ax1.set_title("Animation 1: Stress Loading Trend")

        def update_trend(i):
            line.set_data(range(i), y_data[:i])
            return line,

        ani1 = animation.FuncAnimation(fig1, update_trend, frames=len(y_data), blit=True)
        ani1.save('outputs/animation_stress_trend.gif', writer='pillow', fps=10)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        def update_hist(i):
            ax2.clear()
            sns.histplot(y_data[:i+5], kde=True, ax=ax2, color='purple')
            ax2.set_title(f"Animation 2: Stress Distribution Shift (Frame {i})")
            ax2.set_xlim(np.min(y_data), np.max(y_data))

        ani2 = animation.FuncAnimation(fig2, update_hist, frames=len(y_data)-5, repeat=False)
        ani2.save('outputs/animation_stress_dist.gif', writer='pillow', fps=10)
        print("Status: All Visuals saved to /outputs/.")

if __name__ == "__main__":
    pipeline = FatigueDataPipeline('data/stress_detection.csv')
    pipeline.ingest_data()
    pipeline.clean_and_filter()
    
    analytics = pipeline.compute_engineering_analytics()
    if analytics:
        stats, corr, comp = analytics
        print("\n--- [Section VI] Engineering Analytics ---")
        for k, v in stats.items():
            print(f"{k}: {v:.4f}")
        print(f"Correlation: {corr:.4f}")
        print(f"Group Comparison Difference: {comp:.4f}")
    
    pipeline.generate_visualizations()