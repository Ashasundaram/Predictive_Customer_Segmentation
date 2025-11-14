import matplotlib
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

customer_data = pd.read_csv("csv/customer_segmentation_2.csv")
print(customer_data.head())
customer_data.isna().sum().sum()
customer_data.dropna(inplace=True)
customer_data.isna().sum().sum()
customer_data.describe()
customer_data['Education'].value_counts()
customer_data['Marital_Status'].value_counts()

# Data Cleaning
customer_data['Dt_Customer'] = pd.to_datetime(customer_data['Dt_Customer'],dayfirst=True)
customer_data['Age'] = 2025 - customer_data['Year_Birth']
customer_data['Total_Children'] = customer_data['Kidhome'] + customer_data['Teenhome']

spend_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts']
customer_data['Total_Spending'] = customer_data[spend_cols].sum(axis = 1)

# Ensure Dt_Customer is in datetime format
customer_data['Dt_Customer'] = pd.to_datetime(customer_data['Dt_Customer'], errors='coerce')

# Now calculate days since enrollment
customer_data['Customer_Since'] = (pd.Timestamp('today') - customer_data['Dt_Customer']).dt.days

sns.histplot(customer_data['Age'], bins= 30, kde=True)
plt.title("Age Distribution")
# plt.show()

sns.histplot(customer_data['Income'], bins= 30, kde=True)
plt.title("Income Distribution")
# plt.show()

sns.histplot(customer_data['Total_Spending'], bins= 30, kde=True)
plt.title("Total Spending Distribution")
# plt.show()

sns.boxplot(x= 'Education', y='Income',data= customer_data)
plt.xticks(rotation=45)
plt.title("Income By Education Level")
# plt.show()

sns.boxplot(x= 'Marital_Status', y='Total_Spending',data= customer_data)
plt.xticks(rotation=45)
plt.title("Spending By Marital Status")
# plt.show()

corr = customer_data[['Income','Age','Recency','Total_Spending','NumWebPurchases','NumStorePurchases']].corr()
sns.heatmap(corr,annot=True,cmap='coolwarm')
plt.title('Correlation Matrix')
# plt.show()

pivot_income = customer_data.pivot_table(values = 'Income',index = 'Education',columns ='Marital_Status',aggfunc='mean')

sns.heatmap(pivot_income,annot=True,fmt='.0f',cmap='YlGnBu')
plt.title('Average Income by Education and Marital Status')
# plt.show()

group1 = customer_data.groupby('Education')['Total_Spending'].mean().sort_values(ascending=False)

group1.plot(kind='bar',color='skyblue')
plt.title("Average Spending by Education")
plt.ylabel('Average Total Spending')
plt.xticks(rotation = 45)
# plt.show()

customer_data['AcceptedAny'] = customer_data[['AcceptedCmp1','AcceptedCmp2','AcceptedCmp3','AcceptedCmp4','AcceptedCmp5']].sum(axis = 1)
customer_data['AcceptedAny'] = customer_data['AcceptedAny'].apply(lambda x:1 if x > 0 else 0)
group2 = customer_data.groupby('Marital_Status')['AcceptedAny'].mean().sort_values(ascending=False)

group2.plot(kind='bar',color='orange')
plt.title('Campaign Acceptance Rate By Marital Status ')
plt.ylabel('Acceptance')
plt.xticks(rotation = 45)
# plt.show()

bins = [18,30,40,50,60,70,90]
labels = ['18-29','30-39','40-49','50-59','60-69','70+']
customer_data['AgeGroup'] = pd.cut(customer_data['Age'], bins = bins, labels=labels)
group3 = customer_data.groupby('AgeGroup')['Income'].mean()

group3.plot(kind='bar',color='Green')
plt.title('Averege Income By Age Group')
plt.xlabel('Average Income')
# plt.show()


features = ['Age','Income','Total_Spending','NumWebPurchases','NumStorePurchases','NumWebVisitsMonth','Recency']
X = customer_data[features].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


#Kmeans Algorithm
wcss = []
for i in range(2,10):
    kmeans = KMeans(n_clusters=i)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)


plt.plot(range(2,10),wcss,marker="o")
plt.title('Elbow Method for optimal KMeans')
plt.xlabel('Number')
plt.ylabel('WCSS')
# plt.show()

kmeans = KMeans(n_clusters=6,random_state=42)
customer_data['Cluster'] = kmeans.fit_predict(X_scaled)

# characteristic of the cluster
cluster_summary = customer_data.groupby('Cluster')[features].mean()

# visualize clusters using pca
matplotlib.use('TkAgg')
pca = PCA(n_components= 2)
pca_data = pca.fit_transform(X_scaled)
customer_data['PCA1'],customer_data['PCA2'] = pca_data[:,0],pca_data[:,1]




# cluster labels based on cluster summary
cluster_labels = {
    0: 'Young, Moderate Income, Moderate Visits, High Recency',
    1: 'Old, Moderate Income, Low Visits, Low Recency',
    2: 'Middle Age, High Income, High Visits, Very Low Recency',
    3: 'Middle Age, Low Income, Very High Visits, Moderate Recency',
    4: 'Old, High Income, Very High Visits, Moderate Recency',
    5: 'Old, Low Income, Moderate Visits, Low Recency'
}

# Map the labels to the 'Cluster' column
customer_data['Cluster_Label'] = customer_data['Cluster'].map(cluster_labels)

# Print to verify
# print(customer_data[['Cluster', 'Cluster_Label']].head())

# Plot with labels centered on clusters (using PCA components)
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster_Label', data=customer_data, palette='Set1')
plt.title('Customer Segmentation (PCA) with Cluster Labels')
plt.show()








