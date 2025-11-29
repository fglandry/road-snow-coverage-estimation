import logging
import os
from os.path import dirname, abspath
import requests
import sys
import time

import geopy.distance
import polyline
from tinydb import TinyDB, Query

from maria_db import connect_to_maria_db
from populate_dbs import populate_cameras_road_cond_table, populate_road_cond_table
from save_image import save_image_factory
from utils import get_db_path
from weather import get_weather_from_weather_api

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cameras_dataset")

def get_road_conditions_by_location_description(road_conditions, location_description):
    for road_condition in road_conditions:
        if road_condition["LocationDescription"] == location_description:
            condition = road_condition["Condition"]
            visibility = road_condition["Visibility"]
            drifting = road_condition["Drifting"]
            return (condition, visibility, drifting)
    return (None, None, None)


def save_observation_in_cameras_table(cam, road_conditions, timestamp):
    # Get road conditions for camera
    db_cams_road_cond_table = TinyDB(get_db_path("cameras_road_cond_table.json"), indent=4)
    # db_cameras = TinyDB(get_db_path("cameras_table.json"), indent=4)
    cam_id = cam['Id']
    db_cams_road_cond_table_record = db_cams_road_cond_table.get(Query()['cam_id'] == cam_id)
    location_description = db_cams_road_cond_table_record["closest_road_condition"]
    
    # Get road conditions from Ontario API
    road_conditions = get_road_conditions_by_location_description(road_conditions, location_description)
    if any(e is None for e in road_conditions):
        logger.warning(f"Les conditions pour la camera {cam_id} ne sont pas toutes disponibles")

    # Get weather data from Weather API
    weather = get_weather_from_weather_api(db_cams_road_cond_table_record["lat"], db_cams_road_cond_table_record["long"])

    # Add record to cameras DB
    road_conditions = { 
        "timestamp": timestamp,
        "road_condition": road_conditions[0], 
        "visibility": road_conditions[1],
        "drifting": road_conditions[2],
        "temp_c": weather["current"]["temp_c"] if weather else None,
        "wind_kph": weather["current"]["wind_kph"] if weather else None,
        "precip_mm": weather["current"]["precip_mm"] if weather else None,
        "is_day": weather["current"]["is_day"] if weather else None,
        "weather_condition": weather["current"]["condition"]["text"] if weather else None
    }
    conn = connect_to_maria_db()
    with conn:
        with conn.cursor() as cursor:
            sql = "SELECT DISTINCT `road_cond` FROM `road_conditions`"
            cursor.execute(sql)
            result = cursor.fetchall()
            road_cond_in_db_list = [p["road_cond"] for p in result]
        
        # If we get a new road conditions, add it to the road_conditions table
        for rd in road_conditions["road_condition"]:
            if rd not in road_cond_in_db_list:
                with conn.cursor() as cursor:
                    sql = "INSERT INTO `road_conditions` (`road_cond`) \
                    VALUES (%s)"
                    cursor.execute(sql, (rd))

        # Add a new record to cameras table    
        with conn.cursor() as cursor:
            sql = "INSERT INTO `cameras` (`cam_id`, `timestamp`, `visibility`, `drifting`, `temp_c`, `wind_kph`, `precip_mm`, `is_day`, `weather_condition`) \
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)"
            cursor.execute(sql, (cam_id, road_conditions["timestamp"], road_conditions["visibility"], 
                    road_conditions["drifting"], road_conditions["temp_c"], road_conditions["wind_kph"], road_conditions["precip_mm"],
                    road_conditions["is_day"], road_conditions["weather_condition"][0]))

        for rd in road_conditions["road_condition"]:
            # Get id of record previously added to 'cameras' table 
            with conn.cursor() as cursor:
                sql = "SELECT MAX(`id`) FROM `cameras`"
                cursor.execute(sql)
                result = cursor.fetchall()
                cameras_road_cond_table_cam_id = result[0]["MAX(`id`)"]

            # Get id of corresponding road condition in table 'road_conditions'
            with conn.cursor() as cursor:
                sql = "SELECT `id` FROM `road_conditions` WHERE `road_cond`=%s"
                cursor.execute(sql, (rd,))
                result = cursor.fetchall()
                cameras_road_cond_table_road_cond_id = result[0]["id"]

            # Add record in table 'cameras_road_cond'
            with conn.cursor() as cursor:
                sql = "INSERT INTO `cameras_road_cond` (`cam_id`, `road_cond_id`) \
                VALUES (%s, %s)"
                cursor.execute(sql, (cameras_road_cond_table_cam_id, cameras_road_cond_table_road_cond_id))

        # connection is not autocommit by default. So you must commit to save
        # your changes.
        conn.commit()
    '''
    cur = connect_to_maria_db() 
    cur.execute("INSERT INTO pictures (cam_id,timestamp,visibility,drifting,temp_c,wind_kph,precip_mm,is_day,weather_condition) VALUES (?, ?)", \
        (cam_id, road_conditions["timestamp"], road_conditions["visibility"], road_conditions["drifting"], road_conditions["temp_c"], \
            road_conditions["wind_kph"], road_conditions["precip_mm"], road_conditions["is_day"], road_conditions["weather_condition"]))
    '''
    '''
    cam_id_record = db_cameras.get(Query()['cam_id'] == cam_id)
    if cam_id_record:
        road_conditions_list = cam_id_record["road_conditions"]
        road_conditions_list.append(road_conditions)
        db_cameras.update({"road_conditions": road_conditions_list}, Query()['cam_id'] == cam_id)
    else:
        db_cameras.insert({
                "cam_id": cam['Id'],
                "road_conditions": [road_conditions]
        })
    '''

def query_cameras(cameras, road_conditions):

    if not os.path.isdir('camera_images'):
        os.mkdir('camera_images')

    for idx, cam in enumerate(cameras):

        # Identifier le status de la camera
        cam_status = cam["Status"]
        if cam_status != "Enabled":
            logger.info(f"La camera {cam['Id']} n'est pas disponible")
            continue

        cam_url = cam["Url"]
        image = requests.get(cam_url)
        image_type = image.headers['Content-Type'].split('/')[1]
        if image_type == "jpeg": # les images .png sont en fait des cameras non disponibles
            timestamp = int(time.time())
            camera_string_id = f"cam_{cam['Id']}"
            save_observation_in_cameras_table(cam, road_conditions, timestamp)
            save_image = save_image_factory(destination="aws")
            save_image.save_image(camera_string_id, image_type, timestamp, image.content)       

        #if idx > 20:
        #    break

def get_road_cond():
    db = TinyDB(get_db_path("road_cond_table.json"), indent=4)
    result = db.get(Query()['location_description'] == "From Sault Ste Marie to Gros Cap")
    print(result)

if __name__ == "__main__":

    #get_road_cond()
    #exit()

    # Query Ontario Transport APIs
    result = requests.get("https://511on.ca/api/v2/get/roadconditions")
    road_conditions = result.json()
    result = requests.get("https://511on.ca/api/v2/get/cameras")
    cameras = result.json()



    query_cameras(cameras, road_conditions)

    #populate_cameras_table(cameras)
    
    """
    print(len(road_conditions))

    for cond in road_conditions:
        print(cond['LocationDescription'])
        print(cond['Condition'])
        print(cond['Visibility'])
        print(cond['Drifting'])
        print("")
        print("")
    """

    """
    encoded_polyline = road_conditions[0]["EncodedPolyline"]
    print(encoded_polyline)

    decoded_polyline = polyline.decode(encoded_polyline)
    print(decoded_polyline)

    avg_coord = calculate_average_coordinate(decoded_polyline)
    print("avg_coord: ", avg_coord)
    """