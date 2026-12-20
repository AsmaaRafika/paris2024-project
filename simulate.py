import random
import time
from gradio_client import Client

client = Client("http://127.0.0.1:7860")
sports = ["Fencing", "Rowing", "Golf", "Athletics", "Swimming", "Judo", "Handball", "Football"]
pays = ["FRA", "USA", "CHN", "GBR", "JPN", "ALG", "BRA", "GER", "AUS", "ITA"]

for i in range(40):
    client.predict(random.randint(18, 38), random.randint(155, 200),
                   random.choice(["Female", "Male"]),
                   random.choice(sports), random.choice(pays),
                   api_name="/predire")
    print("prédiction", i + 1)
    time.sleep(0.3)