# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 13:39:10 2026

@author: Manmohan
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

dataset = pd.read_csv(r"C:\Users\dell\GitHub Repositories\Machine-Learning-Projects\01-Data_Splitting\Salary_Data.csv")
x = dataset.iloc[:,:-1]
y = dataset.iloc[:,-1]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y, test_size = 0.20, random_state=0)
    
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(x_train,y_train)

y_pred = model.predict(x_test)

plt.scatter(x_test, y_test, color = 'red')
plt.plot(x_train, model.predict(x_train) ,color = 'blue')
plt.title('Salary vs Experience')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()        

# To Predict the Future
m_slope = model.coef_
c_intercept = model.intercept_

print(m_slope)
print(c_intercept)

pred_12yr_emp_salary = m_slope*12 + c_intercept
print(pred_12yr_emp_salary)

pred_20yr_emp_salary = m_slope*20 + c_intercept
print(pred_20yr_emp_salary)

bias = model.score(x_train,y_train)
print(bias)

variance = model.score(x_test, y_test)
print(variance)

comparison = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print(comparison)

import pickle
# Save the trained model to disk
filename = 'Data_Splitting.pkl'
with open(filename, 'wb') as file:
    pickle.dump(model, file)
print("Model has been pickled and saved as Data_Splitting.pkl")