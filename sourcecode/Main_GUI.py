import tkinter as tk
    
import matplotlib.pyplot as plt 
from tkinter.filedialog import askopenfilename
from tensorflow.keras.models import Sequential
import cv2
from PIL import Image, ImageTk
from tkinter import *      
import tkinter

from tkinter import *
from tkinter import filedialog
import os


from PIL import Image
from numpy import asarray

import numpy as np
from skimage import color
from skimage import io
from tkinter.filedialog import askopenfilename
import cv2

import os
import matplotlib.pyplot as plt 
import cv2
from PIL import ImageTk, Image
from cv2 import *
import random
from PIL import Image as im


root = tk.Tk()

root.geometry("900x470")

root.resizable(width=True, height=True)

root.title(" Stock Price")

root['bg']='bisque'


def startt():
#============================= IMPORT LIBRARIES =============================

    #====================== IMPORT PACKAGES ==================================
    
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split   
    import matplotlib.pyplot as plt
    
    
    #====================== READ INPUT DATA  ==================================
    
    print("--------------------------------------")
    print("============== Input data ============")
    print("--------------------------------------")
    dataframe=pd.read_csv('Stock.csv')
    print(dataframe.head(20))
    
    
    #======================== PREPROCESSING  ==================================
    
    #==== checking missing values =====
    
    print("----------------------------------------------")
    print("============== Data Preprocessing ============")
    print("----------------------------------------------")
    print (dataframe.isnull().sum())
    
    #==== cdrop unwanted columns =====
    
    columns = ['Date', 'Symbol','Series']
    dataframe.drop(columns, inplace=True, axis=1)
    
    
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
    
    #========================== CLASSIFICATION  =============================
    
    #==== LINEAR REGRESSION =====
    
    from sklearn import datasets, linear_model, metrics
    
    # create linear regression object
    reg = linear_model.LinearRegression()
      
    # train the model using the training sets
    reg.fit(X_train, Y_train)
    
    prd_lr=reg.predict(X_test)
    
    
    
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
    
    
    
    Score_1=metrics.mean_absolute_error(Y_test, prd_lrr)
    #Accuracy_1=100-Score_1
    print('Mean Absolute Error:', Score_1)  
    print()
    print('Mean Squared Error:', metrics.mean_squared_error(Y_test, prd_lrr))  
    print()
    print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(Y_test, prd_lrr))) 
    print()
    
    #prediction of stock  
    plt.title("Prediction of Stock----- Lasso regression")
    plt.plot(prd_lrr) 
    plt.show() 








    
#========= FUNCTION FOR QUIT =============

    
def Close():
    root.destroy()

#============ USERNAME ===========

lbl = Label(root, text=" LIVE STOCK PRICE PREDICTION USING ML",font=('Century 20'))
lbl.pack(side=tk.TOP)
lbl.place(x=100, y=50)    
    
    
 #============ SET INPUT ===========


btn = tk.Button(root, text='CLICK HERE ( GET START)',width=35, command=startt,fg='black', bg='light blue')
# .pack()
btn.pack(side=tk.TOP)
btn.place(x=250, y=150)


btn = tk.Button(root, text='QUIT',width=35, command=Close,fg='black', bg='light blue')
# .pack()
btn.pack(side=tk.TOP)
btn.place(x=600, y=150)

root.mainloop()   
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    