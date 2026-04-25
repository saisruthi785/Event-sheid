import requests
from bs4 import BeautifulSoup
import pandas as pd
import time

headers = {"User-Agent": "Mozilla/5.0"}

url = "https://www.eventbrite.com/d/india--hyderabad/events/"

events_data = []

response = requests.get(url, headers=headers)
soup = BeautifulSoup(response.text, "html.parser")

events = soup.find_all("div", class_="discover-search-desktop-card")
for event in events:
    try:
        name = event.find("h3").text.strip()
    except:
        name = ""

    try:
        category = event.find("p").text.strip()
    except:
        category = "General"

    # Dummy values (since real ticket data is hidden)
    rating = 7.0
    popularity = 5000
    duration = 120
    day = "Weekend"
    location = "Hyderabad"

    # Demand logic
    if "Music" in category or "Concert" in name:
        demand = "High"
        price = 1500
    elif "Workshop" in category:
        demand = "Medium"
        price = 800
    else:
        demand = "Low"
        price = 300

    events_data.append([
        name, category, location, day,
        rating, popularity, duration,
        price, demand
    ])

time.sleep(2)

columns = ["Event_Name","Category","Location","Day",
           "Rating","Popularity","Duration",
           "Ticket_Price","Demand"]

df = pd.DataFrame(events_data, columns=columns)

df.to_csv("events_dataset.csv", index=False)
print("✅ Events CSV created!")