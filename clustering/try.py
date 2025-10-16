# ==========================
# 1️⃣ Import Libraries
# ==========================
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import matplotlib.patches as mpatches

# ==========================
# 2️⃣ Load Data
# ==========================
try:
    df = pd.read_csv("vgsales.csv")
except FileNotFoundError:
    print("Error: 'vgsales.csv' not found.")
    df = pd.DataFrame()

# ==========================
# 3️⃣ Basic EDA
# ==========================
if not df.empty:
    print("\nFirst 5 rows:\n", df.head())
    print("\nShape of dataset:", df.shape)
    print("\nSummary statistics:\n", df.describe())
    print("\nAny missing values?", df.isnull().values.any())
    print("\nAny duplicate rows?", df.duplicated().sum())
    
    unique_genres = df['Genre'].unique()
    print("\nUnique genres:", unique_genres)
    
    # ==========================
    # 4️⃣ Bar chart of raw genres
    # ==========================
    genre_counts = df['Genre'].value_counts()
    plt.figure(figsize=(12, 7))
    sns.barplot(x=genre_counts.index, y=genre_counts.values, palette='viridis')
    plt.title('Number of Video Games per Genre', fontsize=16)
    plt.xlabel('Genre', fontsize=12)
    plt.ylabel('Number of Games', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    print("\nGenre Counts:\n", genre_counts)

    # ==========================
    # 5️⃣ Genre Clustering / Mapping
    # ==========================
    genre_mapping = {
        'Action': 'Action & Fighting', 'Fighting': 'Action & Fighting',
        'Adventure': 'Adventure & Role-Playing', 'Role-Playing': 'Adventure & Role-Playing',
        'Puzzle': 'Puzzlers & Strategists', 'Strategy': 'Puzzlers & Strategists', 'Platform': 'Puzzlers & Strategists',
        'Racing': 'Racing & Simulation', 'Simulation': 'Racing & Simulation',
        'Shooter': 'Shooter, Sports & Misc', 'Sports': 'Shooter, Sports & Misc', 'Misc': 'Shooter, Sports & Misc'
    }

    df['Genre_Cluster'] = df['Genre'].map(genre_mapping)
    print("\nDataFrame with new 'Genre_Cluster' column:\n", df[['Name', 'Genre', 'Genre_Cluster']].head())

    # ==========================
    # 6️⃣ Count games per genre cluster
    # ==========================
    cluster_counts = df['Genre_Cluster'].value_counts()
    print("\nCounts for each Genre Cluster:\n", cluster_counts)

    plt.figure(figsize=(10, 6))
    sns.barplot(x=cluster_counts.index, y=cluster_counts.values, palette='plasma')
    plt.title('Number of Video Games per Genre Cluster', fontsize=16)
    plt.xlabel('Genre Cluster', fontsize=12)
    plt.ylabel('Number of Games', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

    # ==========================
    # 7️⃣ K-Means Clustering
    # ==========================
    df_clean = df.dropna(subset=['Year', 'Genre_Cluster', 'Global_Sales']).copy()
    df_clean['Year'] = df_clean['Year'].astype(int)
    df_clean['Global_Sales_Log'] = np.log1p(df_clean['Global_Sales'])  # log transform

    X = df_clean[['Global_Sales_Log']]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    df_clean['KMeans_Cluster'] = kmeans.fit_predict(X_scaled)

    # Map genre clusters to X positions
    genre_list = df_clean['Genre_Cluster'].unique()
    x_pos_map = {genre: i for i, genre in enumerate(genre_list)}
    df_clean['X_Pos'] = df_clean['Genre_Cluster'].map(x_pos_map)

    # Assign colors
    palette = sns.color_palette('viridis', n_colors=len(genre_list))
    genre_color_map = {genre: palette[i] for i, genre in enumerate(genre_list)}

    # 3D Scatter Plot
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(111, projection='3d')
    for genre in genre_list:
        genre_data = df_clean[df_clean['Genre_Cluster'] == genre]
        ax.scatter(genre_data['X_Pos'], genre_data['Year'], genre_data['Global_Sales'],
                   s=20, color=genre_color_map[genre], alpha=0.7, label=genre)
    ax.set_xticks(range(len(genre_list)))
    ax.set_xticklabels(genre_list, rotation=20, ha='right', fontsize=11)
    ax.set_xlabel('Genre Cluster', fontsize=14)
    ax.set_ylabel('Year', fontsize=14)
    ax.set_zlabel('Global Sales (millions)', fontsize=14)
    ax.set_title('K-Means Clusters Projected by Genre and Year', fontsize=18)
    ax.legend(title='Genre Cluster', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)
    plt.tight_layout()
    plt.show()

    # ==========================
    # 8️⃣ DBSCAN Sub-Clustering
    # ==========================
    df_filtered = df_clean[df_clean['Global_Sales'] > 1].copy()
    df_filtered['Sub_Cluster'] = -1
    label_offset = 0

    for cluster_name in df_filtered['Genre_Cluster'].unique():
        subset_df = df_filtered[df_filtered['Genre_Cluster'] == cluster_name]
        features = subset_df[['Year', 'Global_Sales']]
        if len(features) < 2:
            continue
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(features)
        dbscan = DBSCAN(eps=0.4, min_samples=5)
        sub_labels = dbscan.fit_predict(scaled_features)
        unique_sub_labels = sub_labels[sub_labels != -1]
        if len(unique_sub_labels) > 0:
            unique_sub_labels += label_offset
            sub_labels[sub_labels != -1] = unique_sub_labels
            df_filtered.loc[df_filtered['Genre_Cluster'] == cluster_name, 'Sub_Cluster'] = sub_labels
            label_offset += len(set(unique_sub_labels))

    df_filtered.to_csv('vgsales_with_subclusters.csv', index=False)
    print("\nDBSCAN sub-cluster data saved to 'vgsales_with_subclusters.csv'")

    # Plot DBSCAN Sub-Clusters
    plt.figure(figsize=(16, 10))
    sns.scatterplot(data=df_filtered, x='Year', y='Global_Sales',
                    hue='Sub_Cluster', style='Genre_Cluster',
                    s=100, palette='deep')
    plt.title('DBSCAN Sub-Clusters within each Genre Cluster', fontsize=18)
    plt.xlabel('Year of Release', fontsize=12)
    plt.ylabel('Global Sales (millions)', fontsize=12)
    plt.legend(title='Sub-Cluster ID', bbox_to_anchor=(1.05, 1), loc=2)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('dbscan_subclusters_plot.png')
    plt.show()
    print("\nDBSCAN sub-cluster plot saved as 'dbscan_subclusters_plot.png'")

else:
    print("Dataset is empty. Please provide 'vgsales.csv'.")
