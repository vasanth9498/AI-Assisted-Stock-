#====================== IMPORT PACKAGES ==================================

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split   
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
import matplotlib.image as mpimg
import matplotlib.pyplot as plt



import base64
# ================ Background image ===
# st.set_page_config(page_title="Data Explorer", layout="wide")

st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:36px;">{"Artificial Intelligence assisted Stock Management System"}</h1>', unsafe_allow_html=True)


def add_bg_from_local(image_file):
    with open(image_file, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url(data:image/{"png"};base64,{encoded_string.decode()});
        background-size: cover
    }}
    </style>
    """,
    unsafe_allow_html=True
    )
add_bg_from_local('1.jpg')
# with st.sidebar:
import pandas as pd



#====================== READ INPUT DATA  ==================================

print("--------------------------------------")
print("============== Input data ============")
print("--------------------------------------")
dataframe=pd.read_csv('Stock.csv')
print(dataframe.head(20))

aa = dataframe['Date']
bb = dataframe['Symbol']

my_df = pd.DataFrame({
    'Name':bb,
    'Color':aa
})

with st.sidebar:
    
    col1, col2 = st.columns(2)
    name_selection = col1.multiselect('Select Bank ', my_df.Name.unique().tolist(), key='names')
    color_selection = col2.multiselect('Date ', my_df.Color.unique().tolist(), key='color')
    CB = st.checkbox('Evaluate')
    if CB:
        st.write(name_selection)
        st.write(color_selection[0])
        # try:
        ls = aa == str(color_selection[0])
        st.write(aa)
        
        res = [i for i, val in enumerate(ls) if val]
        st.write(res)
        st.write('Close Price : ',dataframe['Close Price'][res])
try:
    
    st.write('Close Price : ',dataframe['Close Price'][res])

except:
    print('')
#======================== PREPROCESSING  ==================================

#==== checking missing values =====
CB2 = st.checkbox('List Internal Procedures')
if CB2:
    st.write(dataframe)
    print("----------------------------------------------")
    print("============== Data Preprocessing ============")
    print("----------------------------------------------")
    print (dataframe.isnull().sum())
    
    #==== cdrop unwanted columns =====
    
    columns = ['Date', 'Symbol','Series']
    dataframe.drop(columns, inplace=True, axis=1)
    
    st.write("----------------------------------------------")
    st.write("============== Data Preprocessing ============")
    st.write("----------------------------------------------")
    
    #========================== DATA SPLITTING   =============================
    
    #===== test and train ======
    
    xx=dataframe.drop('Close Price',axis=1)
    yy=dataframe['Close Price']
    
    X_train, X_test, Y_train, Y_test = train_test_split(xx,yy,test_size=0.3,random_state=40)
    
    
    print("====================================================")
    print("------------------ Data Splitting ------------------")
    print("====================================================")
    print()
    print("Total number of data's in input         :",dataframe.shape[0])
    print() 
    print("Total number of data's in training part :",X_train.shape[0])
    print()
    print("Total number of data's in testing part :",X_test.shape[0])
    print()
    
    st.write("====================================================")
    st.write("------------------ Data Splitting ------------------")
    st.write("====================================================")
    print()
    st.write("Total number of data's in input         :",dataframe.shape[0])
    print() 
    st.write("Total number of data's in training part :",X_train.shape[0])
    print()
    st.write("Total number of data's in testing part :",X_test.shape[0])
    print()
    
    #========================== CLASSIFICATION  =============================
    
    #==== LINEAR REGRESSION =====
    
    from sklearn import datasets, linear_model, metrics
    
    # create linear regression object
    reg = linear_model.LinearRegression()
      
    # train the model using the training sets
    reg.fit(X_train, Y_train)
    
    prd_lr=reg.predict(X_test)
    
    
    
    st.write("====================================================")
    st.write("------------------Linear Regression ------------------")
    st.write("====================================================")
    print()
    
    print("====================================================")
    print("------------------Linear Regression ------------------")
    print("====================================================")
    print()
    
    
    
    Score_1=metrics.mean_absolute_error(Y_test, prd_lr)
    #Accuracy_1=100-Score_1
    print('Mean Absolute Error:', Score_1)  
    print()
    print('Mean Squared Error:', metrics.mean_squared_error(Y_test, prd_lr))  
    print()
    print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(Y_test, prd_lr))) 
    print()
    
    st.write('Mean Absolute Error:', Score_1)  
    print()
    st.write('Mean Squared Error:', metrics.mean_squared_error(Y_test, prd_lr))  
    print()
    st.write('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(Y_test, prd_lr))) 
    
    #prediction of stock 
    plt.title("Prediction of Stock ---- Linear Regression")
    plt.plot(prd_lr) 
    plt.show() 
    
    
    #==== LASSO REGRESSION =====
    
    
    # create linear regression object
    reg1 = linear_model.Lasso()
      
    # train the model using the training sets
    reg1.fit(X_train, Y_train)
    
    prd_lrr=reg1.predict(X_test)
    
    
    
    print("====================================================")
    print("------------------Lasso Regression ------------------")
    print("====================================================")
    print()
    
    st.write("====================================================")
    st.write("------------------Lasso Regression ------------------")
    st.write("====================================================")
    
    Score_1=metrics.mean_absolute_error(Y_test, prd_lrr)
    #Accuracy_1=100-Score_1
    print('Mean Absolute Error:', Score_1)  
    print()
    print('Mean Squared Error:', metrics.mean_squared_error(Y_test, prd_lrr))  
    print()
    print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(Y_test, prd_lrr))) 
    print()
    
    
    st.write('Mean Absolute Error:', Score_1)  
    print()
    st.write('Mean Squared Error:', metrics.mean_squared_error(Y_test, prd_lrr))  
    print()
    st.write('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(Y_test, prd_lrr))) 
    print()
    
    
    #prediction of stock  
    plt.title("Prediction of Stock----- Lasso regression")
    plt.plot(prd_lrr) 
    plt.show() 
    
    # Scatter plot for Linear Regression
    fig =plt.figure(figsize=(8, 6))
    plt.scatter(Y_test, prd_lr, color='blue', label='Actual vs Predicted (Linear Regression)')
    plt.plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], 'k--', lw=2)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title('Actual vs Predicted (Linear Regression)')
    plt.legend()
    plt.show()
    st.pyplot(fig)
    
    # Histogram of Residuals for Linear Regression
    fig = plt.figure(figsize=(8, 6))
    residuals_lr = Y_test - prd_lr
    plt.hist(residuals_lr, bins=20, edgecolor='black')
    plt.xlabel('Residuals')
    plt.ylabel('Frequency')
    plt.title('Histogram of Residuals (Linear Regression)')
    st.pyplot(fig)
    
    
    # Scatter plot for Lasso Regression
    fig = plt.figure(figsize=(8, 6))
    plt.scatter(Y_test, prd_lrr, color='red', label='Actual vs Predicted (Lasso Regression)')
    plt.plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], 'k--', lw=2)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title('Actual vs Predicted (Lasso Regression)')
    plt.legend()
    st.pyplot(fig)
    
    # Histogram of Residuals for Lasso Regression
    fig = plt.figure(figsize=(8, 6))
    residuals_lrr = Y_test - prd_lrr
    plt.hist(residuals_lrr, bins=20, edgecolor='black', color='red')
    plt.xlabel('Residuals')
    plt.ylabel('Frequency')
    plt.title('Histogram of Residuals (Lasso Regression)')
    st.pyplot(fig)
    
    		

    st.line_chart(dataframe['Prev Close'])
    st.line_chart(dataframe['Open Price'])
    st.line_chart(dataframe['High Price'])
    st.line_chart(dataframe['Low Price'])
    st.line_chart(dataframe['Last Price'])
