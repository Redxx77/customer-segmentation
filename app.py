import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="Customer Segmentation System",
    page_icon="📊",
    layout="wide"
)

# -----------------------------------
# LOAD DATASET
# -----------------------------------

df = pd.read_csv(
    "dataset/customer_segmentation_2000.csv"
)

# -----------------------------------
# PREPROCESSING
# -----------------------------------

features = [
    "Annual_Income",
    "Spending_Score",
    "Purchase_Frequency",
    "Online_Shopping_Score"
]

X = df[features]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------------
# TRAIN MODEL
# -----------------------------------

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

# Save model
joblib.dump(kmeans, "kmeans_model.pkl")
joblib.dump(scaler, "scaler.pkl")

# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.title("🎯 Customer Input")

income = st.sidebar.slider(
    "Annual Income",
    20000,
    150000,
    50000
)

spending = st.sidebar.slider(
    "Spending Score",
    1,
    100,
    50
)

frequency = st.sidebar.slider(
    "Purchase Frequency",
    1,
    50,
    20
)

online_score = st.sidebar.slider(
    "Online Shopping Score",
    1,
    100,
    40
)

# -----------------------------------
# MAIN TITLE
# -----------------------------------

st.title("📊 Customer Segmentation System")

st.markdown("""
This system uses **K-Means Clustering**
to group customers based on purchasing behavior.
""")

# -----------------------------------
# PREDICTION
# -----------------------------------

if st.button("Predict Customer Segment"):

    input_data = np.array([[
        income,
        spending,
        frequency,
        online_score
    ]])

    input_scaled = scaler.transform(input_data)

    cluster = int(
        kmeans.predict(input_scaled)[0]
    )

    cluster_names = {
        0: "💰 Budget Customers",
        1: "👑 Premium Customers",
        2: "🛍️ Regular Customers",
        3: "🔥 High Spenders",
        4: "📉 Low Spenders"
    }

    result = cluster_names.get(
        cluster,
        "Unknown"
    )

    st.success(
        f"Predicted Segment: {result}"
    )

# -----------------------------------
# DATASET PREVIEW
# -----------------------------------

st.subheader("📄 Dataset Preview")

st.dataframe(df.head(20))

# -----------------------------------
# CLUSTER VISUALIZATION
# -----------------------------------

st.subheader("📈 Customer Segmentation Graph")

fig, ax = plt.subplots(figsize=(10, 6))

for cluster in sorted(df["Cluster"].unique()):

    cluster_data = df[
        df["Cluster"] == cluster
    ]

    ax.scatter(
        cluster_data["Annual_Income"],
        cluster_data["Spending_Score"],
        label=f"Cluster {cluster}"
    )

# Plot centroids
centroids = scaler.inverse_transform(
    kmeans.cluster_centers_
)

ax.scatter(
    centroids[:, 0],
    centroids[:, 1],
    s=300,
    marker="X",
    label="Centroids"
)

ax.set_xlabel("Annual Income")
ax.set_ylabel("Spending Score")
ax.set_title("Customer Segments")

ax.legend()

st.pyplot(fig)

# -----------------------------------
# CLUSTER SUMMARY
# -----------------------------------

st.subheader("📊 Cluster Analysis")

summary = df.groupby("Cluster")[
    [
        "Annual_Income",
        "Spending_Score",
        "Purchase_Frequency"
    ]
].mean()

st.dataframe(summary)

# -----------------------------------
# FOOTER
# -----------------------------------

st.markdown("---")

st.markdown("""
### 🚀 Technologies Used
- Python
- Streamlit
- Pandas
- Scikit-learn
- Matplotlib
- K-Means Clustering
""")