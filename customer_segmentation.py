import matplotlib
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# cluster labels based on cluster summary
CLUSTER_LABELS = {
    0: 'Young, Moderate Income, Moderate Visits, High Recency',
    1: 'Old, Moderate Income, Low Visits, Low Recency',
    2: 'Middle Age, High Income, High Visits, Very Low Recency',
    3: 'Middle Age, Low Income, Very High Visits, Moderate Recency',
    4: 'Old, High Income, Very High Visits, Moderate Recency',
    5: 'Old, Low Income, Moderate Visits, Low Recency'
}

def preprocess_and_cluster(csv_file,current_year=2025):
    customer_data = pd.read_csv(csv_file)
    customer_data.dropna(inplace=True)

    # Data Cleaning
    customer_data['Dt_Customer'] = pd.to_datetime(customer_data['Dt_Customer'],
                                                  dayfirst=True)
    customer_data['Age'] = current_year - customer_data['Year_Birth']
    customer_data['Total_Children'] = customer_data['Kidhome'] + customer_data[
        'Teenhome']

    spend_cols = ['MntWines', 'MntFruits', 'MntMeatProducts',
                  'MntFishProducts', 'MntSweetProducts']
    customer_data['Total_Spending'] = customer_data[spend_cols].sum(axis=1)

    # Ensure Dt_Customer is in datetime format
    customer_data['Dt_Customer'] = pd.to_datetime(customer_data['Dt_Customer'],
                                                  errors='coerce')

    # Now calculate days since enrollment
    customer_data['Customer_Since'] = (pd.Timestamp('today') -
                                       customer_data['Dt_Customer']).dt.days

    customer_data['AcceptedAny'] = customer_data[
        ['AcceptedCmp1', 'AcceptedCmp2', 'AcceptedCmp3', 'AcceptedCmp4',
         'AcceptedCmp5']].sum(axis=1)
    customer_data['AcceptedAny'] = customer_data['AcceptedAny'].apply(
        lambda x: 1 if x > 0 else 0)
    bins = [18, 30, 40, 50, 60, 70, 90]
    labels = ['18-29', '30-39', '40-49', '50-59', '60-69', '70+']
    customer_data['AgeGroup'] = pd.cut(customer_data['Age'], bins=bins,
                                       labels=labels)

    features = ['Age', 'Income', 'Total_Spending', 'NumWebPurchases',
                'NumStorePurchases', 'NumWebVisitsMonth', 'Recency']
    X = customer_data[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Kmeans Algorithm
    wcss = []
    for i in range(2, 10):
        kmeans = KMeans(n_clusters=i)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    kmeans = KMeans(n_clusters=6, random_state=42)
    customer_data['Cluster'] = kmeans.fit_predict(X_scaled)
    customer_data['Cluster_Label'] = customer_data['Cluster'].map(CLUSTER_LABELS)

   # visualize clusters using pca
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(X_scaled)
    customer_data['PCA1'], customer_data['PCA2'] = pca_data[:, 0], pca_data[:,1]
    return customer_data, scaler, kmeans


def predict_cluster(input_features, scaler, kmeans):
    input_features = np.array(input_features).flatten()
    input_scaled = scaler.transform([input_features])
    cluster_pred = kmeans.predict(input_scaled)[0]
    label_pred = CLUSTER_LABELS.get(cluster_pred, 'Unknown cluster')
    return cluster_pred, label_pred