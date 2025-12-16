# ------------------------------------------------------------
# STREAMLIT APP – MIS RURAL HOUSING DEVELOPMENT
# Save as: app.py
# Run using: streamlit run app.py
# ------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="MIS Rural Housing Clustering", layout="wide")


# ------------------------------------------------------------
# App Header
# ------------------------------------------------------------
st.title("🏡 MIS – Rural Housing Development")
st.subheader("Unsupervised Clustering Dashboard")


# ------------------------------------------------------------
# File Upload
# ------------------------------------------------------------
uploaded = st.file_uploader("📤 Upload Rural Housing CSV File", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.success("Dataset Loaded Successfully!")
    st.write("### Preview of Uploaded Data")
    st.dataframe(df.head())
    
    # Show missing values info
    if df.isnull().sum().sum() > 0:
        st.warning(f"⚠️ Dataset contains {df.isnull().sum().sum()} missing values. They will be imputed with median values.")
        with st.expander("Show Missing Values Details"):
            st.write("Missing values per column:")
            st.dataframe(df.isnull().sum().to_frame(name="Missing Count"))

    # ------------------------------------------------------------
    # Numerical Columns (Based on Metadata + Training File)
    # ------------------------------------------------------------
    num_cols = [
        "house_age_years", "rooms", "monthly_income_INR",
        "distance_to_road_km", "population_density_per_km2",
        "glcm_entropy", "glcm_energy", "glcm_contrast",
        "glcm_homogeneity", "vulnerability_score"
    ]
    
    # Check if all required columns exist
    missing_cols = [col for col in num_cols if col not in df.columns]
    if missing_cols:
        st.error(f"❌ Missing required columns: {missing_cols}")
        st.stop()
    
    # Filter numerical data
    df_num = df[num_cols].copy()
    
    # ------------------------------------------------------------
    # IMPUTATION for missing values
    # ------------------------------------------------------------
    st.write("### 🔧 Data Preprocessing")
    
    # Show pre-imputation stats
    if df_num.isnull().sum().sum() > 0:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Missing Values Before", df_num.isnull().sum().sum())
        
        # Impute missing values
        imputer = SimpleImputer(strategy='median')
        df_num_imputed = pd.DataFrame(
            imputer.fit_transform(df_num),
            columns=df_num.columns,
            index=df_num.index
        )
        
        with col2:
            st.metric("Missing Values After", df_num_imputed.isnull().sum().sum())
        
        # Replace original with imputed
        df_num = df_num_imputed
        
        # Show imputation details
        with st.expander("Imputation Details"):
            st.write("Median values used for imputation:")
            median_values = pd.Series(imputer.statistics_, index=df_num.columns)
            st.dataframe(median_values.to_frame(name="Median Value"))
    
    # ------------------------------------------------------------
    # Scaling
    # ------------------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_num)

    # ------------------------------------------------------------
    # PCA
    # ------------------------------------------------------------
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    df["PCA1"] = X_pca[:, 0]
    df["PCA2"] = X_pca[:, 1]

    # ------------------------------------------------------------
    # KMeans
    # ------------------------------------------------------------
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_scaled)

    # ------------------------------------------------------------
    # Create Vulnerability Classes
    # ------------------------------------------------------------
    df["vuln_class"] = pd.qcut(df["vulnerability_score"], q=3,
                               labels=["Low", "Medium", "High"])

    # ------------------------------------------------------------
    # Main Dashboard Tabs
    # ------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Cluster Visualization", "🔥 Cluster Insights",
         "🔎 Vulnerability Matrix", "📥 Download Results"]
    )

    # ------------------------------------------------------------
    # TAB 1 – PCA VISUALIZATION
    # ------------------------------------------------------------
    with tab1:
        st.subheader("📌 PCA Cluster Visualization")
        
        # Add PCA variance info
        col1, col2 = st.columns([2, 1])
        with col1:
            fig, ax = plt.subplots(figsize=(8,6))
            scatter = sns.scatterplot(x=df["PCA1"], y=df["PCA2"], hue=df["cluster"],
                            palette="Set1", ax=ax, s=100)
            ax.set_title(f"Clusters in 2D PCA Space (Total Variance: {pca.explained_variance_ratio_.sum():.2%})")
            ax.set_xlabel(f"PCA1 ({pca.explained_variance_ratio_[0]:.2%} variance)")
            ax.set_ylabel(f"PCA2 ({pca.explained_variance_ratio_[1]:.2%} variance)")
            
            # Add cluster centers
            centers = kmeans.cluster_centers_
            centers_pca = pca.transform(centers)
            ax.scatter(centers_pca[:, 0], centers_pca[:, 1], c='black', 
                      marker='X', s=200, label='Cluster Centers')
            ax.legend()
            
            st.pyplot(fig)
        
        with col2:
            st.write("#### PCA Variance")
            st.write(f"**PC1:** {pca.explained_variance_ratio_[0]:.2%}")
            st.write(f"**PC2:** {pca.explained_variance_ratio_[1]:.2%}")
            st.write(f"**Total:** {pca.explained_variance_ratio_.sum():.2%}")
            
            st.write("#### Cluster Centers (Original Space)")
            cluster_summary = pd.DataFrame(
                centers,
                columns=num_cols,
                index=[f"Cluster {i}" for i in range(3)]
            )
            st.dataframe(cluster_summary.T.style.background_gradient(cmap='RdYlGn_r'))

    # ------------------------------------------------------------
    # TAB 2 – CLUSTER INSIGHTS
    # ------------------------------------------------------------
    with tab2:
        st.subheader("📌 Cluster Analysis & Feature Insights")

        col1, col2 = st.columns(2)

        with col1:
            st.write("### Cluster Distribution")
            cluster_counts = df["cluster"].value_counts().sort_index()
            fig1, ax1 = plt.subplots()
            ax1.bar([f"Cluster {i}" for i in cluster_counts.index], cluster_counts.values)
            ax1.set_ylabel("Count")
            ax1.set_title("Number of Houses per Cluster")
            st.pyplot(fig1)

        with col2:
            st.write("### Average Vulnerability per Cluster")
            avg_vul = df.groupby("cluster")["vulnerability_score"].mean()
            fig2, ax2 = plt.subplots()
            ax2.bar([f"Cluster {i}" for i in avg_vul.index], avg_vul.values)
            ax2.set_ylabel("Average Vulnerability Score")
            ax2.set_title("Vulnerability by Cluster")
            st.pyplot(fig2)

        st.write("### Feature Summary by Cluster")
        
        # Calculate mean values per cluster
        cluster_stats = df.groupby("cluster")[num_cols].mean()
        
        # Display cluster stats and counts separately
        col_stats, col_counts = st.columns([3, 1])
        
        with col_stats:
            st.write("**Mean Values per Cluster:**")
            st.dataframe(cluster_stats.style.background_gradient(cmap='RdYlGn_r', axis=0))
        
        with col_counts:
            st.write("**Count per Cluster:**")
            counts_df = cluster_counts.to_frame(name="Count")
            st.dataframe(counts_df)
        
        # Top features per cluster
        st.write("#### Key Characteristics per Cluster")
        for cluster_id in sorted(df["cluster"].unique()):
            cluster_data = df[df["cluster"] == cluster_id]
            with st.expander(f"Cluster {cluster_id} - {len(cluster_data)} houses"):
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Avg Age", f"{cluster_data['house_age_years'].mean():.1f} years")
                with col_b:
                    st.metric("Avg Income", f"₹{cluster_data['monthly_income_INR'].mean():,.0f}")
                with col_c:
                    st.metric("Avg Distance to Road", f"{cluster_data['distance_to_road_km'].mean():.1f} km")
                with col_a:
                    st.metric("Avg Rooms", f"{cluster_data['rooms'].mean():.1f}")
                with col_b:
                    st.metric("Avg Vulnerability", f"{cluster_data['vulnerability_score'].mean():.1f}")
                with col_c:
                    st.metric("Vulnerability Class", 
                             f"{cluster_data['vuln_class'].value_counts().index[0]}")

    # ------------------------------------------------------------
    # TAB 3 – VULNERABILITY HEATMAP
    # ------------------------------------------------------------
    with tab3:
        st.subheader("📌 Vulnerability vs Cluster Matrix")

        cross = pd.crosstab(df["vuln_class"], df["cluster"], 
                           rownames=["Vulnerability"], 
                           colnames=["Cluster"])

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.heatmap(cross, annot=True, cmap="RdYlGn", fmt="d", ax=ax,
                   cbar_kws={'label': 'Number of Houses'})
        ax.set_title("Cluster vs Vulnerability Class Distribution")
        
        st.pyplot(fig)

        st.write("### Matrix Table")
        st.dataframe(cross.style.background_gradient(cmap='RdYlGn', axis=1))
        
        # Interpretation
        st.write("#### Interpretation Guide:")
        st.write("- **High vulnerability + Any Cluster**: Critical priority for intervention")
        st.write("- **Medium vulnerability**: Moderate priority")
        st.write("- **Low vulnerability**: Lower priority, monitor periodically")

    # ------------------------------------------------------------
    # TAB 4 – DOWNLOAD FINAL CSV
    # ------------------------------------------------------------
    with tab4:
        st.subheader("📥 Download Clustered Dataset")
        
        # Show preview of output
        st.write("### Preview of Output Data")
        output_cols = ["house_id", "cluster", "vuln_class", "PCA1", "PCA2", "vulnerability_score"]
        # Only include columns that exist in the dataframe
        available_cols = [col for col in output_cols if col in df.columns]
        if "house_id" not in df.columns:
            # Add an index column as house_id if not present
            df_output = df[available_cols].copy()
            df_output.insert(0, "house_id", range(1, len(df) + 1))
            available_cols.insert(0, "house_id")
        else:
            df_output = df[available_cols]
        
        st.dataframe(df_output.head())
        
        # Download button
        csv = df_output.to_csv(index=False).encode("utf-8")
        st.download_button("Download Clustered CSV",
                           data=csv,
                           file_name="rural_housing_clustered_output.csv",
                           mime="text/csv",
                           help="Download the full dataset with cluster assignments")
        
        # Statistics summary
        st.write("### Summary Statistics")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Houses", len(df))
        with col2:
            st.metric("Clusters Created", df["cluster"].nunique())
        with col3:
            st.metric("High Vulnerability", len(df[df["vuln_class"] == "High"]))

else:
    st.info("📁 Please upload a CSV file to begin analysis.")
    st.write("### Sample Data Format")
    st.code("""Required columns for clustering:
- house_age_years
- rooms
- monthly_income_INR
- distance_to_road_km
- population_density_per_km2
- glcm_entropy
- glcm_energy
- glcm_contrast
- glcm_homogeneity
- vulnerability_score

Optional columns (for reference):
- house_id, village_id, state, district, etc.""")
    
    # Quick test option
    st.write("### Quick Test")
    if st.button("Generate Sample Data for Testing"):
        # Create a simple sample dataframe
        np.random.seed(42)
        sample_data = {
            "house_id": range(1, 51),
            "house_age_years": np.random.randint(1, 40, 50),
            "rooms": np.random.randint(1, 6, 50),
            "monthly_income_INR": np.random.randint(5000, 30000, 50),
            "distance_to_road_km": np.round(np.random.uniform(0.1, 5.0, 50), 1),
            "population_density_per_km2": np.random.randint(100, 600, 50),
            "glcm_entropy": np.round(np.random.uniform(3.5, 6.5, 50), 2),
            "glcm_energy": np.round(np.random.uniform(0.1, 0.7, 50), 2),
            "glcm_contrast": np.round(np.random.uniform(200, 700, 50), 1),
            "glcm_homogeneity": np.round(np.random.uniform(0.05, 0.65, 50), 2),
            "vulnerability_score": np.round(np.random.uniform(5, 95, 50), 1)
        }
        
        sample_df = pd.DataFrame(sample_data)
        csv = sample_df.to_csv(index=False).encode("utf-8")
        
        st.download_button(
            label="Download Sample CSV (50 rows)",
            data=csv,
            file_name="sample_test_data.csv",
            mime="text/csv"
        )