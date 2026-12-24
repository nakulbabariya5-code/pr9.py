
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
def ensure_sample_dataset(file_path="data/sales_data.csv"):

    if not os.path.exists(file_path):

        folder = os.path.dirname(file_path)

        if folder:
            os.makedirs(folder, exist_ok=True)

        sample_df = pd.DataFrame({

            "SalesID": [1, 2, 3, 4, 5, 6, 7, 8],

            "Product": [
                "Product A", "Product B", "Product C",
                "Product D", "Product E", "Product A",
                "Product B", "Product C"
            ],

            "Region": [
                "North", "East", "West Coast", "South",
                "Central", "North", "East", "South"
            ],

            "Sales": [
                1200, 1500, 1800, 2000,
                2500, 1300, 1600, 1900
            ],

            "Profit": [
                200, 300, 400, 350,
                500, 250, 320, 380
            ],

            "Year": [
                2023, 2023, 2023, 2024,
                2024, 2024, 2025, 2025
            ]

        })

        sample_df.to_csv(file_path, index=False)

        print("Sample dataset created successfully!")


# ================= MAIN CLASS =================

class SalesDataAnalyzer:

    def __init__(self, file_path=None):

        self.data = None
        self.last_figure = None

        if file_path:
            self.load_data(file_path)

    def __del__(self):
        plt.close("all")

    # ================= LOAD DATA =================

    def load_data(self, file_path):

        try:

            self.data = pd.read_csv(file_path)

            print("Dataset loaded successfully!")

            print(self.data.head())

        except FileNotFoundError:

            print(f"Error: File '{file_path}' not found.")

        except Exception as e:

            print("Error loading dataset:", e)

    # ================= CHECK DATA =================

    def _check_loaded(self):

        if self.data is None:

            print("Please load a dataset first (Option 1).")

            return False

        return True

    def explore_data(self):

        if not self._check_loaded():
            return

        print("\n== Explore Data ==")

        print("1. Display first 5 rows")
        print("2. Display last 5 rows")
        print("3. Display column names")
        print("4. Display data types")
        print("5. Display basic information")

        sub = input("Enter your choice: ").strip()

        if sub == "1":

            print(self.data.head())

        elif sub == "2":

            print(self.data.tail())

        elif sub == "3":

            print(list(self.data.columns))

        elif sub == "4":

            print(self.data.dtypes)

        elif sub == "5":

            self.data.info()

        else:

            print("Invalid choice.")
    def clean_data(self):

        if not self._check_loaded():
            return

        print("\n== Handle Missing Data ==")

        print("1. Display missing rows")
        print("2. Fill missing values with mean")
        print("3. Drop missing rows")
        print("4. Replace missing values")

        sub = input("Enter your choice: ").strip()

        missing_rows = self.data[self.data.isna().any(axis=1)]

        if sub == "1":

            if missing_rows.empty:

                print("No missing values found!")

            else:

                print(missing_rows)

        elif sub == "2":

            numeric_cols = self.data.select_dtypes(
                include="number"
            ).columns

            self.data[numeric_cols] = self.data[numeric_cols].fillna(
                self.data[numeric_cols].mean()
            )

            print("Missing numeric values filled with mean.")

        elif sub == "3":

            self.data = self.data.dropna().reset_index(drop=True)

            print("Missing rows dropped successfully.")

        elif sub == "4":

            val = input("Enter replacement value: ")

            self.data = self.data.fillna(val)

            print("Missing values replaced successfully.")

        else:

            print("Invalid choice.")
    def mathematical_operations(self):

        if not self._check_loaded():
            return

        if "Sales" not in self.data.columns:

            print("Sales column not found.")

            return

        sales_arr = pd.to_numeric(
            self.data["Sales"], errors="coerce"
        ).to_numpy(dtype=float)

        print("\nNumPy Array:")
        print(sales_arr)

        print("\nFirst 3 Elements:")
        print(sales_arr[:3])

        print("\nSales with 10% Growth:")
        print(np.round(sales_arr * 1.10, 2))

        if "Profit" in self.data.columns:

            profit_arr = pd.to_numeric(
                self.data["Profit"], errors="coerce"
            ).to_numpy(dtype=float)

            margin = np.divide(
                profit_arr,
                sales_arr,
                out=np.zeros_like(profit_arr),
                where=sales_arr != 0
            ) * 100

            print("\nProfit Margin (%):")
            print(np.round(margin, 2))
    def combine_data(self, other_dataframe):

        if not self._check_loaded():
            return None

        combined = pd.concat(
            [self.data, other_dataframe],
            ignore_index=True
        )

        self.data = combined

        print("Combined DataFrame:")
        print(self.data)

        return self.data
    def split_data(self, column="Region"):

        if not self._check_loaded():
            return {}

        if column not in self.data.columns:

            print("Column not found.")

            return {}

        groups = {
            k: v.copy()
            for k, v in self.data.groupby(column)
        }

        for name, df_part in groups.items():

            print(f"\n--- {column}: {name} ---")

            print(df_part)

        return groups
    def search_sort_filter(self):

        if not self._check_loaded():
            return

        print("\n== DataFrame Operations ==")

        print("1. Search by Product")
        print("2. Sort by Column")
        print("3. Filter by Region")
        print("4. NumPy Operations")
        print("5. Split Dataset")
        print("6. Combine Dataset")
        print("7. Pivot Table and GroupBy")

        sub = input("Enter your choice: ").strip()

        if sub == "1":

            if "Product" not in self.data.columns:
                print("Product column not found.")
                return

            term = input("Enter product name: ").strip()

            result = self.data[
                self.data["Product"].astype(str).str.contains(
                    term, case=False, na=False
                )
            ]

            print(result)

        elif sub == "2":

            col = input("Enter column name: ").strip()

            if col in self.data.columns:

                asc = input("Ascending? (y/n): ").lower() == "y"

                print(
                    self.data.sort_values(
                        by=col,
                        ascending=asc
                    )
                )

            else:

                print("Column not found.")

        elif sub == "3":

            if "Region" not in self.data.columns:
                print("Region column not found.")
                return

            reg = input("Enter Region: ").strip()

            print(
                self.data[
                    self.data["Region"].astype(str).str.lower()
                    == reg.lower()
                ]
            )

        elif sub == "4":

            self.mathematical_operations()

        elif sub == "5":

            self.split_data("Region")

        elif sub == "6":

            if self.data.empty:
                print("Dataset is empty.")
                return

            extra = self.data.iloc[[0]].copy()

            if "SalesID" in extra.columns:

                extra["SalesID"] = (
                    pd.to_numeric(
                        self.data["SalesID"],
                        errors="coerce"
                    ).max() + 1
                )

            self.combine_data(extra)

        elif sub == "7":

            self.create_pivot_table()

        else:

            print("Invalid choice.")
    def aggregate_functions(self):

        if not self._check_loaded():
            return

        numeric = self.data.select_dtypes(
            include="number"
        )

        print("\nSums:")
        print(numeric.sum())

        print("\nMeans:")
        print(numeric.mean())

        print("\nCounts:")
        print(numeric.count())

    # ================= STATISTICAL ANALYSIS =================

    def statistical_analysis(self):

        if not self._check_loaded():
            return

        print("\n== Descriptive Statistics ==")

        print(self.data.describe())

        numeric = self.data.select_dtypes(
            include="number"
        )

        print("\nStandard Deviation:")
        print(numeric.std())

        print("\nVariance:")
        print(numeric.var())

        print("\nQuantiles:")

        print(
            numeric.quantile([0.25, 0.50, 0.75])
        )

        self.aggregate_functions()

    # ================= PIVOT TABLE =================

    def create_pivot_table(self):

        if not self._check_loaded():
            return

        required = {"Region", "Product", "Sales"}

        if required.issubset(self.data.columns):

            pivot = pd.pivot_table(

                self.data,

                values="Sales",

                index="Region",

                columns="Product",

                aggfunc="sum",

                fill_value=0

            )

            print("\nPivot Table:")
            print(pivot)

            region_share = (

                self.data["Sales"]

                / self.data.groupby("Region")["Sales"].transform("sum")

                * 100

            )

            print("\nRegion Sales Share (%):")

            print(region_share.round(2))

        else:

            print("Required columns not found.")

    # ================= VISUALIZATION =================

    def visualize_data(self):

        if not self._check_loaded():
            return

        print("\n== Data Visualization ==")

        print("1. Bar Plot")
        print("2. Line Plot")
        print("3. Scatter Plot")
        print("4. Pie Chart")
        print("5. Histogram")
        print("6. Stack Plot")
        print("7. Subplots")
        print("8. Seaborn Heatmap and Box Plot")

        sub = input("Enter your choice: ").strip()

        sns.set_theme(style="whitegrid")

        fig, ax = plt.subplots(figsize=(8, 5))

        try:

            if sub in ["1", "2", "3"]:

                x_col = input("Enter X-axis column: ").strip()

                y_col = input("Enter Y-axis column: ").strip()

                if x_col not in self.data.columns or y_col not in self.data.columns:
                    print("Invalid column name.")
                    return

                if sub == "1":

                    ax.bar(
                        self.data[x_col].astype(str),
                        self.data[y_col]
                    )

                    ax.set_title(f"{y_col} by {x_col}")

                elif sub == "2":

                    ax.plot(
                        self.data[x_col],
                        self.data[y_col],
                        marker="o"
                    )

                    ax.set_title(f"{y_col} over {x_col}")

                else:

                    ax.scatter(
                        self.data[x_col],
                        self.data[y_col]
                    )

                    ax.set_title(f"{x_col} vs {y_col}")

                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)

            elif sub == "4":

                cat_col = input("Enter category column: ").strip()

                val_col = input("Enter numeric column: ").strip()

                if cat_col not in self.data.columns or val_col not in self.data.columns:
                    print("Invalid column name.")
                    return

                grouped = self.data.groupby(cat_col)[val_col].sum()

                ax.pie(
                    grouped,
                    labels=grouped.index,
                    autopct="%1.1f%%"
                )

                ax.set_title(f"{val_col} Share by {cat_col}")

            elif sub == "5":

                col = input("Enter numeric column: ").strip()

                if col not in self.data.columns:
                    print("Column not found.")
                    return

                values = pd.to_numeric(
                    self.data[col],
                    errors="coerce"
                ).dropna()

                ax.hist(
                    values,
                    bins=6,
                    edgecolor="black"
                )

                ax.set_title(f"Distribution of {col}")

            elif sub == "6":

                if "Sales" not in self.data.columns:
                    print("Sales column not found.")
                    return

                x = np.arange(len(self.data))

                y1 = pd.to_numeric(
                    self.data["Sales"],
                    errors="coerce"
                ).fillna(0).to_numpy()

                y2 = (
                    pd.to_numeric(
                        self.data["Profit"],
                        errors="coerce"
                    ).fillna(0).to_numpy()
                    if "Profit" in self.data.columns
                    else y1 * 0.2
                )

                ax.stackplot(
                    x,
                    y1,
                    y2,
                    labels=["Sales", "Profit"]
                )

                ax.set_title("Sales and Profit Stack Plot")

                ax.legend()

            elif sub == "7":

                plt.close(fig)

                fig, axes = plt.subplots(
                    1, 2,
                    figsize=(11, 4)
                )

                if {"Product", "Sales"}.issubset(self.data.columns):

                    axes[0].bar(
                        self.data["Product"],
                        self.data["Sales"]
                    )

                    axes[0].set_title("Sales by Product")

                    axes[1].plot(
                        self.data["Sales"],
                        marker="o"
                    )

                    axes[1].set_title("Sales Trend")

                else:

                    plt.close(fig)

                    print("Product or Sales column not found.")

                    return

            elif sub == "8":

                if not {"Region", "Sales"}.issubset(self.data.columns):
                    plt.close(fig)
                    print("Region or Sales column not found.")
                    return

                plt.close(fig)

                fig, axes = plt.subplots(
                    1, 2,
                    figsize=(11, 4)
                )

                corr = self.data.select_dtypes(
                    include="number"
                ).corr()

                sns.heatmap(
                    corr,
                    annot=True,
                    cmap="coolwarm",
                    ax=axes[0]
                )

                axes[0].set_title("Correlation Heatmap")

                sns.boxplot(
                    data=self.data,
                    x="Region",
                    y="Sales",
                    ax=axes[1]
                )

                axes[1].set_title("Sales Box Plot")

            else:

                plt.close(fig)

                print("Invalid choice.")

                return

            plt.tight_layout()

            self.last_figure = fig

            plt.show()

        except Exception as e:

            plt.close(fig)

            print("Visualization Error:", e)

  

    def save_visualization(self, file_name):

        if self.last_figure is None:

            print("Generate a visualization first.")

            return

        try:

            self.last_figure.savefig(
                file_name,
                dpi=150,
                bbox_inches="tight"
            )

            print("Visualization saved successfully!")

        except Exception as e:

            print("Error saving visualization:", e)




def main():

    ensure_sample_dataset("data/sales_data.csv")

    analyzer = SalesDataAnalyzer()

    while True:

        print("\n DATA ANALYSIS")

        print("1. Load Dataset")
        print("2. Explore Data")
        print("3. DataFrame Operations")
        print("4. Handle Missing Data")
        print("5. Statistical Analysis")
        print("6. Data Visualization")
        print("7. Save Visualization")
        print("8. Exit")

        choice = input("Enter your choice: ").strip()

        if choice == "1":

            path = input("Enter CSV file path: ").strip().strip('"')

            analyzer.load_data(path)

        elif choice == "2":

            analyzer.explore_data()

        elif choice == "3":

            analyzer.search_sort_filter()

        elif choice == "4":

            analyzer.clean_data()

        elif choice == "5":

            analyzer.statistical_analysis()

        elif choice == "6":

            analyzer.visualize_data()

        elif choice == "7":

            fname = input(
                "Enter file name (e.g. sales_plot.png): "
            ).strip()

            if fname:

                analyzer.save_visualization(fname)

        elif choice == "8":

            print("Thank you for using Sales Data Analyzer!")

            break

        else:

            print("Invalid choice. Please try again.")

if __name__ == "__main__":

    main()