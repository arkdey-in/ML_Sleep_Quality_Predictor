import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder , StandardScaler 
from sklearn.model_selection import train_test_split 
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error , r2_score
import pickle
import matplotlib.pyplot as plt
import seaborn as sns


path="Sleep_health_and_lifestyle_dataset.csv"
df_main=pd.read_csv(path)
df=df_main.copy()


# df_main.head()


df['BMI_Category'] = df['BMI_Category'].replace('Normal Weight', 'Normal')

# Extraction: Convert "120/80" into two separate integers
df[['Systolic_BP', 'Diastolic_BP']] = df['Blood_Pressure'].str.split('/', expand=True).astype(int)


drop_df=df.drop(columns=['Person_ID','Blood_Pressure'])

# drop_df.head(20)

# Features Extraction

drop_df['Gender'] = drop_df['Gender'].map({'Male': 1, 'Female': 0})


bmi_map = {'Normal': 0, 'Overweight': 1, 'Obese': 2}
drop_df['BMI_Category'] = drop_df['BMI_Category'].map(bmi_map)

#Label Encoding
le1_Occupation=LabelEncoder()

drop_df['Occupation'] = le1_Occupation.fit_transform(drop_df['Occupation'])
# drop_df['BMI_Category'] = le.fit_transform(drop_df['BMI_Category'])


drop_df['Sleep_Disorder'] = drop_df['Sleep_Disorder'].fillna('None')
le2_sleep = LabelEncoder()
drop_df['Sleep_Disorder'] = le2_sleep.fit_transform(drop_df['Sleep_Disorder'])

drop_df.head()

# Split Data
columns = ['Gender','Age','Occupation','Sleep_Duration','Physical_Activity_Level','Stress_Level','BMI_Category','Heart_Rate','Daily_Steps','Sleep_Disorder','Systolic_BP','Diastolic_BP']
X = drop_df[columns]
y = drop_df['Quality_of_Sleep']

X_train ,  X_test , y_train ,y_test = train_test_split(X,y , test_size=0.2 , random_state=42)



# Features Scalling 
scaler = StandardScaler()

X_train[columns] = scaler.fit_transform(X_train[columns])

X_test[columns] = scaler.transform(X_test[columns])




#Train model 

model = RandomForestRegressor(n_estimators=100, n_jobs=-1,random_state=42)

model.fit(X_train,y_train)


#Save model
pickle.dump(le1_Occupation,open("le1_Occupation.pkl","wb"))
pickle.dump(le2_sleep,open("le2_sleep.pkl","wb"))
pickle.dump(scaler, open("scaler.pkl","wb"))
pickle.dump(model, open("model.pkl","wb"))

le1_Occupation.transform


print("Encoder Classes:", le2_sleep.classes_)