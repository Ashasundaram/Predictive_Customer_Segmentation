import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from customer_segmentation import preprocess_and_cluster, predict_cluster

st.title("Predictive Customer Segmentation")
st.write("Enter customer details to predict the segment.")

# File uploader
uploaded_file = st.file_uploader("Choose a customer segmentation CSV file", type="csv")
if uploaded_file is not None:
    uploaded_file.seek(0)
    # customer_data = pd.read_csv(uploaded_file)
    customer_data, scaler,kmeans = preprocess_and_cluster(uploaded_file)

    #plot
    st.subheader('Clustered Customer Segmentation')
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster_Label',
                              data=customer_data,
                              palette='Set1', ax=ax)
    ax.set_title('Customer Segmentation (PCA) with Cluster Labels')
    # Move legend outside the plot at top right
    box = ax.get_position()
    ax.set_position([box.x0, box.y0, box.width * 0.85, box.height])
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5),
              title='Cluster_Label')
    st.pyplot(fig)

    #individual cluster
    st.subheader('Enter Customer Details to Predict Cluster')
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    income = st.number_input("Income", min_value=0, max_value=1000000,
                             value=50000)
    total_spending = st.number_input("Total Spending (sum of purchases)",
                                     min_value=0, max_value=1000000, value=1000)
    num_web_purchases = st.number_input("Number of Web Purchases", min_value=0,
                                        max_value=100, value=5)
    num_store_purchases = st.number_input("Number of Store Purchases",
                                          min_value=0, max_value=100, value=5)
    num_web_visits = st.number_input("Number of Web Visits per Month ",
                                     min_value=0, max_value=100, value=10)
    recency = st.number_input("Recency (days since last purchase)",
                              min_value=0, max_value=356, value=30)

    input_data = pd.DataFrame({
        "Age" : [age],
        "Income" : [income],
        "Total_Spending" : [total_spending],
        "NumWebPurchases" : [num_web_purchases],
        "NumStorePurchases" : [num_store_purchases],
        "NumWebVisitsMonth" : [num_web_visits],
        "Recency" : [recency]
    })

    if st.button('Predict Cluster'):
        cluster_pred, label_pred = predict_cluster(input_data, scaler, kmeans)
        st.success(f'This customer belongs to cluster: {cluster_pred} ({label_pred})')