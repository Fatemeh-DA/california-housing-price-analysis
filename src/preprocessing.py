from sklearn.impute import SimpleImputer


# Data manipulation
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    LabelEncoder
)


class DataFrameSelector(BaseEstimator, TransformerMixin): 
    def __init__(self, attribute_names): 
        self.attribute_names = attribute_names 
    def fit(self, X, y=None): 
        return self 
    def transform(self, X): 
        return X[self.attribute_names].values 
    
    
class CombinedAttributesAdder(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self
    def transform(self, X):
        rooms_ix = 3
        bedrooms_ix = 4
        population_ix = 5
        households_ix = 6

        rooms_per_household = X[:, rooms_ix] / X[:, households_ix]
        population_per_household = X[:, population_ix] / X[:, households_ix]
        bedrooms_per_room = X[:, bedrooms_ix] / X[:, rooms_ix]

        return np.c_[
            X,
            rooms_per_household,
            population_per_household,
            bedrooms_per_room
        ] 

def prepare_data(df):

    y = df["median_house_value"]
    X = df.drop("median_house_value", axis=1)

    num_attribs = X.select_dtypes(exclude="object").columns
    cat_attribs = X.select_dtypes(include="object").columns

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("attribs_adder", CombinedAttributesAdder()),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

    X_prepared = full_pipeline.fit_transform(X)
    
    num_features = list(num_attribs) + [
    "rooms_per_household",
    "population_per_household",
    "bedrooms_per_room"
]

    cat_encoder = full_pipeline.named_transformers_["cat"].named_steps["onehot"]
    cat_features = list(cat_encoder.get_feature_names_out(cat_attribs))

    feature_names = num_features + cat_features    
    

    X_prepared = pd.DataFrame(
        X_prepared,
        columns=feature_names,
        index=X.index
    )

    return X_prepared, y