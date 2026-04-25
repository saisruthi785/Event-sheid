
import pandas as pd
import pickle

df = pd.read_csv("events_dataset.csv")

le_cat   = pickle.load(open("le_cat.pkl",  "rb"))
le_loc   = pickle.load(open("le_loc.pkl",  "rb"))
le_day   = pickle.load(open("le_day.pkl",  "rb"))
le_trust = pickle.load(open("le_trust.pkl","rb"))
trust_model = pickle.load(open("event_trust.pkl","rb"))

df_enc = df.copy()
df_enc["Category"] = le_cat.transform(df_enc["Category"])
df_enc["Location"] = le_loc.transform(df_enc["Location"])
df_enc["Day"]      = le_day.transform(df_enc["Day"])

features = ["Category","Location","Day","Rating","Popularity","Duration","Ticket_Price"]
df["Predicted_Trust"] = le_trust.inverse_transform(trust_model.predict(df_enc[features]))

print(df[df["Predicted_Trust"]=="Trusted"][["Event_Name","Category","Location","Day","Rating","Popularity","Duration","Ticket_Price"]])