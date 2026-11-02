import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import root_mean_squared_error
from sklearn.tree import export_text

from Homework3.ClassificationUtils import *

df = pd.read_csv("data/car_fuel_efficiency_2026.csv")

CATEGORIAL = [
	'origin',
	'fuel_type',
	'drivetrain']

NUMERICAL = [
	'model_year',
	'num_doors',
	'engine_displacement',
	'num_cylinders',
	'horsepower',
	'vehicle_weight',
	'acceleration']

for c in list(df.dtypes.index):		
	df[c] = df[c].fillna('NA') if c in CATEGORIAL else df[c].fillna(0.0)
	
df_full_train, df_train, df_val, df_test = ClassificationUtils.split_data(df)
y_train, y_val, y_test = ClassificationUtils.prepare_target(df_train, df_val, df_test, 'fuel_efficiency_mpg')
df_train, df_val, df_test = ClassificationUtils.prepare_data(df_train, df_val, df_test, 'fuel_efficiency_mpg')

dv = DictVectorizer(sparse=True)
X_train = ClassificationUtils.ohe_data(df_train, dv, True)
X_val = ClassificationUtils.ohe_data(df_val, dv, False)

dt = DecisionTreeRegressor(max_depth=1)
dt.fit(X_train, y_train)

print(export_text(dt, feature_names=list(dv.get_feature_names_out())))


rf = RandomForestRegressor(n_estimators=10, random_state=1)
rf.fit(X_train, y_train)

# print(export_text(rf, feature_names=list(dv.get_feature_names_out())))

y_pred = rf.predict(X_val)
print(f"# 2. RMSE { root_mean_squared_error(y_val, y_pred) } ")

print("\n# 3. estimator | RMSE")
for estimator in [10, 50, 100, 150]:
	rf2 = RandomForestRegressor(n_estimators=estimator, random_state=1)
	rf2.fit(X_train, y_train)

	y_pred_2 = rf2.predict(X_val)
	print(f" { estimator } | { root_mean_squared_error(y_val, y_pred_2) } ")
	
print("\n# 4. depth | estimator | RMSE")
for depth in [10, 15, 20, 25]:
	for estimator in [10, 50, 100, 150]:
		rf3 = RandomForestRegressor(n_estimators=estimator, max_depth=depth, random_state=1)
		rf3.fit(X_train, y_train)
	
		y_pred_3 = rf3.predict(X_val)
		print(f" { depth } | { estimator } | { root_mean_squared_error(y_val, y_pred_3) } ")
rf3 = RandomForestRegressor(n_estimators=10, max_depth=20, random_state=1)
rf3.fit(X_train, y_train)
		
y_pred = rf3.predict(X_val)

importances = pd.Series(rf3.feature_importances_, index=dv.get_feature_names_out())
print(f"# 5. Feature Importances\n{ importances.sort_values(ascending=False) }")