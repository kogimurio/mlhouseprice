from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

app = FastAPI(title="House Price Prediction API")


# To allow React to communicate with FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Loading the saved model
model_pipeline = joblib.load("house_price_voting_model.joblib")

expected_columns = ['MSSubClass', 'MSZoning', 'LotFrontage', 'LotArea', 'Street',
       'Alley', 'LotShape', 'LandContour', 'Utilities', 'LotConfig',
       'LandSlope', 'Neighborhood', 'Condition1', 'Condition2', 'BldgType',
       'HouseStyle', 'OverallQual', 'OverallCond', 'YearBuilt', 'YearRemodAdd',
       'RoofStyle', 'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrType',
       'MasVnrArea', 'ExterQual', 'ExterCond', 'Foundation', 'BsmtQual',
       'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinSF1',
       'BsmtFinType2', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF', 'Heating',
       'HeatingQC', 'CentralAir', 'Electrical', '1stFlrSF', '2ndFlrSF',
       'LowQualFinSF', 'GrLivArea', 'BsmtFullBath', 'BsmtHalfBath', 'FullBath',
       'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr', 'KitchenQual',
       'TotRmsAbvGrd', 'Functional', 'Fireplaces', 'FireplaceQu', 'GarageType',
       'GarageYrBlt', 'GarageFinish', 'GarageCars', 'GarageArea', 'GarageQual',
       'GarageCond', 'PavedDrive', 'WoodDeckSF', 'OpenPorchSF',
       'EnclosedPorch', '3SsnPorch', 'ScreenPorch', 'PoolArea', 'PoolQC',
       'Fence', 'MiscFeature', 'MiscVal', 'MoSold', 'YrSold', 'SaleType',
       'SaleCondition', 'SalePrice', 'LotFrontagenan', 'MasVnrAreanan',
       'GarageYrBltnan']

# High-impact features exposed to react UI
class HouseFeatures(BaseModel):
    OverallQual: int = 5
    GrLivArea: float = 1500.0
    GarageCars: int = 2
    TotalBsmtSF: float = 1000.0
    YearBuilt: int = 2000
    FullBath: int = 2
    NeighborHood: str = 'CollgCr'
    
@app.post("/predict")
def predict_price(features: HouseFeatures):
    try:
        # Setting all columns to NaN so the model SimpleImputer handle them
        input_data = {col: np.nan for col in expected_columns}
        
        # Overwrite with the values from React
        user_inputs = features.model_dump()
        input_data.update(user_inputs)
        
        # Creating single-row DataFrame preserving exact comlumn order
        df = np.DataFrame([input_data])[expected_columns]
        
        # Predict SalePrice
        log_pred = model_pipeline.predict(df)[0]
        predicted_price = float(np.exp(log_pred))
        
        return {
            "predicted_price": round(predicted_price, 2),
            "log_preditcion": round(float(log_pred), 4)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))