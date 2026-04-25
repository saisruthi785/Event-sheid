import requests
from bs4 import BeautifulSoup
import pandas as pd
import time

# Headers to avoid blocking
HEADERS = {
    "User-Agent": "Mozilla/5.0"
}

# IMDb Telugu movies (India)
BASE_URL = "https://www.imdb.com/search/title/?title_type=feature&countries=in&languages=te"

all_movies = []

for start in [1, 51]:   # first 2 pages (100 movies approx)
    url = f"{BASE_URL}&start={start}"
    response = requests.get(url, headers=HEADERS)

    soup = BeautifulSoup(response.text, "html.parser")

    movies = soup.find_all("div", class_="lister-item mode-advanced")

    for m in movies:
        try:
            name = m.h3.a.text.strip()
        except:
            name = ""

        try:
            genre = m.find("span", class_="genre").text.strip()
        except:
            genre = ""

        try:
            rating = float(m.find("strong").text)
        except:
            rating = 0

        try:
            votes = int(m.find("span", attrs={"name": "nv"})["data-value"])
        except:
            votes = 0

        try:
            duration = int(m.find("span", class_="runtime").text.replace(" min",""))
        except:
            duration = 0

        # --- Feature Engineering ---
        language = "Telugu"
        release_day = "Friday"
        weekend = 1
        holiday = 0
        star_power = rating

        # Demand logic
        if rating >= 8:
            demand = "High"
            price = 250
        elif rating >= 6.5:
            demand = "Medium"
            price = 180
        else:
            demand = "Low"
            price = 120

        all_movies.append([
            name, genre, language, release_day,
            rating, votes, duration,
            star_power, weekend, holiday,
            price, demand
        ])

    time.sleep(2)

# Create DataFrame
columns = [
    "Movie_Name","Genre","Language","Release_Day",
    "IMDb_Rating","Votes","Duration",
    "Star_Power","Weekend","Holiday",
    "Ticket_Price","Demand"
]

df = pd.DataFrame(all_movies, columns=columns)

# Clean data
df = df[df["Movie_Name"] != ""]
df.drop_duplicates(inplace=True)

# Save CSV
df.to_csv("movies_dataset.csv", index=False, encoding="utf-8")

print("✅ CSV file created successfully!")
print("Total records:", len(df))