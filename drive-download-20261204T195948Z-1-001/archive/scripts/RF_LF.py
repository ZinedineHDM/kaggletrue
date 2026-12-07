import geopandas as gpd
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

change_type_map = {'Demolition': 0, 'Road': 1, 'Residential': 2, 'Commercial': 3, 'Industrial': 4,
       'Mega Projects': 5}

## Read csvs

train_df = gpd.read_file('train.geojson', index_col=0)
test_df = gpd.read_file('test.geojson', index_col=0)

## Features

train_x = pd.DataFrame({"area": train_df.geometry.area, "perimeter": train_df.geometry.length, "compacity": 4 * np.pi * train_df.area / (train_df.length ** 2 + 1e-6)})
train_y = train_df['change_type'].apply(lambda x: change_type_map[x])

test_x = pd.DataFrame({"area": test_df.geometry.area, "perimeter": test_df.geometry.length, "compacity": 4 * np.pi * test_df.area / (test_df.length ** 2 + 1e-6)})

print (train_x.shape, train_y.shape, test_x.shape)

## Train RandomForestClassifier

rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clf.fit(train_x, train_y)
pred_y = rf_clf.predict(test_x)
print (pred_y.shape)

## Save results to submission file
pred_df = pd.DataFrame(pred_y, columns=['change_type'])
pred_df.to_csv("rf_first_submission.csv", index=True, index_label='Id')
