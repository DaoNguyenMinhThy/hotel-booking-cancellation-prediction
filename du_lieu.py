import os
import urllib.request
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_PATH = os.path.join(BASE_DIR, "hotel_bookings.csv")
DATA_URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv"

urllib.request.urlretrieve(DATA_URL, SAVE_PATH)

df = pd.read_csv(SAVE_PATH)
print(f"Tai thanh cong! Da luu tai: {SAVE_PATH}")
print(f"Kich thuoc du lieu: {df.shape[0]:,} dong x {df.shape[1]} cot")