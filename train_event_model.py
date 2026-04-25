import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("events_dataset.csv")
print("✅ Dataset Loaded")
print(df.head())


# -------------------------------
# 2. Add Trust_Label Column
# -------------------------------
# OLD - too strict on price
df['Trust_Label'] = df.apply(
    lambda row: 'Trusted' if (row['Rating'] > 3.5 and
                               row['Ticket_Price'] < 500 and
                               row['Popularity'] > 60) else 'Risky', axis=1
)

# NEW - balanced thresholds matching your actual data
df['Trust_Label'] = df.apply(
    lambda row: 'Trusted' if (row['Rating'] >= 7.0 and
                               row['Ticket_Price'] <= 1500 and
                               row['Popularity'] >= 1000) else 'Risky', axis=1
)
df.to_csv("events_dataset.csv", index=False)
print("✅ Trust_Label added and saved")


# -------------------------------
# 3. Handle Missing Values
# -------------------------------
df.fillna(0, inplace=True)


# -------------------------------
# 4. Encode Categorical Data
# -------------------------------
le_cat = LabelEncoder()
le_loc = LabelEncoder()
le_day = LabelEncoder()
le_dem = LabelEncoder()
le_trust = LabelEncoder()

df["Category"] = le_cat.fit_transform(df["Category"])
df["Location"] = le_loc.fit_transform(df["Location"])
df["Day"] = le_day.fit_transform(df["Day"])
df["Demand"] = le_dem.fit_transform(df["Demand"])
df["Trust_Label"] = le_trust.fit_transform(df["Trust_Label"])  # Trusted=1, Risky=0


# -------------------------------
# 5. Feature Selection
# -------------------------------
X = df.drop(["Event_Name", "Demand", "Trust_Label"], axis=1)
y_class = df["Demand"]
y_reg = df["Ticket_Price"]
y_trust = df["Trust_Label"]


# -------------------------------
# 6. Train-Test Split
# -------------------------------
X_train, X_test, y_train_c, y_test_c = train_test_split(
    X, y_class, test_size=0.2, random_state=42
)
_, _, y_train_r, y_test_r = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)
_, _, y_train_t, y_test_t = train_test_split(
    X, y_trust, test_size=0.2, random_state=42
)


# -------------------------------
# 7. Train All 3 Models
# -------------------------------
clf = RandomForestClassifier(n_estimators=100, random_state=42)
reg = RandomForestRegressor(n_estimators=100, random_state=42)
trust_model = RandomForestClassifier(n_estimators=100, random_state=42)

clf.fit(X_train, y_train_c)
reg.fit(X_train, y_train_r)
trust_model.fit(X_train, y_train_t)


# -------------------------------
# 8. Predictions
# -------------------------------
y_pred_c = clf.predict(X_test)
y_pred_r = reg.predict(X_test)
y_pred_t = trust_model.predict(X_test)


# -------------------------------
# 9. Evaluation
# -------------------------------
print("\n🎯 DEMAND CLASSIFICATION RESULTS")
print("Accuracy:", round(accuracy_score(y_test_c, y_pred_c) * 100, 2), "%")
print(classification_report(y_test_c, y_pred_c))

print("\n💰 PRICE REGRESSION RESULTS")
mae = mean_absolute_error(y_test_r, y_pred_r)
rmse = np.sqrt(mean_squared_error(y_test_r, y_pred_r))
r2 = r2_score(y_test_r, y_pred_r)
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 2))

print("\n🛡️ TRUST CLASSIFICATION RESULTS")
print("Accuracy:", round(accuracy_score(y_test_t, y_pred_t) * 100, 2), "%")
# NEW
print(classification_report(y_test_t, y_pred_t, labels=list(range(len(le_trust.classes_))), target_names=le_trust.classes_))


# -------------------------------
# 10. Save All Models & Encoders
# -------------------------------
pickle.dump(clf,         open("event_demand.pkl", "wb"))
pickle.dump(reg,         open("event_price.pkl",  "wb"))
pickle.dump(trust_model, open("event_trust.pkl",  "wb"))

pickle.dump(le_cat,   open("le_cat.pkl",   "wb"))
pickle.dump(le_loc,   open("le_loc.pkl",   "wb"))
pickle.dump(le_day,   open("le_day.pkl",   "wb"))
pickle.dump(le_dem,   open("le_dem.pkl",   "wb"))
pickle.dump(le_trust, open("le_trust.pkl", "wb"))

print("\n✅ All models saved successfully!")


# -------------------------------
# 11. Sample Prediction
# -------------------------------
sample = X_test.iloc[0:1]

demand_pred = clf.predict(sample)
price_pred  = reg.predict(sample)
trust_pred  = trust_model.predict(sample)

demand_label = le_dem.inverse_transform(demand_pred)
trust_label  = le_trust.inverse_transform(trust_pred)

print("\n🔍 SAMPLE PREDICTION")
print("Predicted Demand:", demand_label[0])
print("Recommended Price: ₹", int(price_pred[0]))
print("Trust Status:", trust_label[0])