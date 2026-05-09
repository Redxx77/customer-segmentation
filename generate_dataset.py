import pandas as pd
import numpy as np

# Reproducibility
np.random.seed(42)

# Number of rows
rows = 2000

# Generate customer data
data = {
    "Customer_ID": [f"CUST_{i+1}" for i in range(rows)],

    "Age": np.random.randint(18, 65, rows),

    "Gender": np.random.choice(
        ["Male", "Female"],
        rows
    ),

    "Annual_Income": np.random.randint(
        20000,
        150000,
        rows
    ),

    "Spending_Score": np.random.randint(
        1,
        100,
        rows
    ),

    "Purchase_Frequency": np.random.randint(
        1,
        50,
        rows
    ),

    "Online_Shopping_Score": np.random.randint(
        1,
        100,
        rows
    ),

    "Family_Size": np.random.randint(
        1,
        8,
        rows
    ),

    "Membership_Years": np.random.randint(
        1,
        15,
        rows
    )
}

# Create dataframe
df = pd.DataFrame(data)

# Customer categories
conditions = [
    (df["Annual_Income"] > 100000) &
    (df["Spending_Score"] > 70),

    (df["Annual_Income"] < 40000) &
    (df["Spending_Score"] < 40),

    (df["Spending_Score"] > 80),

    (df["Purchase_Frequency"] > 30)
]

choices = [
    "Premium",
    "Budget",
    "High Spender",
    "Regular"
]

df["Customer_Type"] = np.select(
    conditions,
    choices,
    default="Standard"
)

# Save dataset
df.to_csv(
    "dataset/customer_segmentation_2000.csv",
    index=False
)

print("✅ Dataset Generated Successfully!")
print("📁 File saved in dataset folder")
print("\nDataset Preview:\n")

print(df.head())