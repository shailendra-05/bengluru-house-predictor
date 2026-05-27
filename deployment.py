import pandas as pd 
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor

house_data = pd.read_csv(r"C:\Users\shail\OneDrive\Desktop\Bengaluru_House_Data.csv")
# print(house_data.head())
# print(house_data.info())  
# print(house_data.describe())
print(house_data.columns.tolist())
#checking null values in our data
print(house_data.isnull().sum())
#dropping data that is empty 
house_data =house_data.drop(columns=["society"])
house_data=house_data.dropna(subset=["location","size","bath"]) #removing rows with empty data
# here we extracted all the values from str to float and drop size as it will be no use
house_data["bhk"] = house_data["size"].str.extract(r"(\d+)")
house_data["bhk"] = house_data["bhk"].astype(float)
house_data = house_data.drop(["size"],axis =1)
#checking our data
print(house_data["total_sqft"].dtype)
def convert_sqft(area):
    try:
        if "-"in str(area):
            low,high = area.split("-")
            return (float(low) +float(high))/2
        return float(area)
    except:
        return None
house_data["total_sqft"] = house_data["total_sqft"].apply(convert_sqft)
print(house_data["total_sqft"].dtype)
house_data =  house_data.dropna(subset=["total_sqft"])

#splitting our data into train and validate
X = house_data.drop(["price"],axis =1)
y = house_data["price"]


#preprocessing  of data
categorical_cols = X.select_dtypes(include= ["object"]).columns.tolist()
numerical_cols = [cname for cname in X.columns if X[cname].dtype in ["int64","float64"]]

numerical_transformer = SimpleImputer(strategy="most_frequent")
categorical_transformer = Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("onehot",OneHotEncoder(handle_unknown="ignore",))])

preprocessor = ColumnTransformer(
    transformers = [("num",numerical_transformer,numerical_cols),
                   ("cat",categorical_transformer,categorical_cols)]
)
#making model dict to iterate and get model out of it
model = RandomForestRegressor(n_estimators=100,random_state=0)
my_pipeline = Pipeline(steps=[("preprocessor",preprocessor),
                                  ("model",model)])
my_pipeline.fit(X,y)

joblib.dump(my_pipeline,"house_predictor_model.pkl")
print("Model saved succefully")
