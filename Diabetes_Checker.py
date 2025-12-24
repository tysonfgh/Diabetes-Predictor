import joblib as jb
import numpy as np
import pandas as pd
model=jb.load("Models/Diabetes_predictor.joblib")
pipeline=jb.load("Models/pipeline.joblib")
user=[]
user.append(float(input("Enter the Number of Pregnancies")))
user.append(float(input("Enter the Blood Glucose Level")))
user.append(float(input("Enter your Blood Pressure")))
user.append(float(input("Enter your Skin Thickness")))
user.append(float(input("Enter your Insulin Level")))
user.append(float(input("Enter the BMI")))
user.append(float(input("Enter the Value of your Diabetes Pedigree Function")))
user.append(float(input("Enter your age")))
arr=np.array(user).reshape(1,-1)
arr1=pipeline.transform(arr)
arr2=model.predict(arr1)
if(arr2[0]==1):
    print("You Have Diabetes")
else:
    print("You Do not have Diabetes")

