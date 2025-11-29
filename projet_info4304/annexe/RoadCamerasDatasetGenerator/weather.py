import json
import logging
import os
import requests

from utils import get_keys_path

logger = logging.getLogger("cameras_dataset")

def get_weather_from_weather_api(lat, long):

    # Get Weather API key
    weather_api_key = ""
    with open(get_keys_path("weather_api_keys.txt"), "r") as file:
        for line in file:
            weather_api_key = line.strip()

    result = requests.get(f"http://api.weatherapi.com/v1/current.json?key={weather_api_key}&q={lat}, {long}&aqi=no")
    if result.status_code != 200:
        logger.error("Une erreur est arrivee apres avoir rejoint Weather API")
        return None
    
    return json.loads(result.content)