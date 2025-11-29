import geopy.distance
import os
import polyline
from tinydb import TinyDB, Query

import logging

logger = logging.getLogger("cameras_dataset")

def calculate_average_coordinate(polyline):
    lat_sum = 0
    long_sum = 0
    for coord in polyline:
        lat_sum += coord[0]
        long_sum += coord[1]
    lat_avg = lat_sum / len(polyline)
    long_avg = long_sum / len(polyline)
    return (lat_avg, long_avg)

def populate_road_cond_table(road_conditions):
    db = TinyDB(f"{os.path.dirname(os.getcwd())}/road_cond_table.json", indent=4)
    for road_cond in road_conditions:
        encoded_polyline = road_cond["EncodedPolyline"]
        decoded_polyline = polyline.decode(encoded_polyline)
        avg_coord = calculate_average_coordinate(decoded_polyline)
        db.insert({"location_description": road_cond["LocationDescription"], "avg_lat": avg_coord[0], "avg_long": avg_coord[1]})

def populate_cameras_road_cond_table(cameras):

    def find_closest_road_condition(road_cond_db, cam_lat, cam_long):
        cam_coord = (cam_lat, cam_long)
        min_distance = float('inf')
        closest_location_description = ""
        closest_coord = None

        road_conds = road_cond_db.all()
        for cond in road_conds:
            logger.debug(f"Processing {cond['location_description']}")
            cond_coord = (cond["avg_lat"], cond["avg_long"])
            distance = geopy.distance.distance(cond_coord, cam_coord).km
            if distance < min_distance:
                min_distance = distance
                closest_location_description = cond["location_description"]
                closest_coord = cond_coord

        return closest_location_description, closest_coord, min_distance

    cameras_db = TinyDB(f"{os.path.dirname(os.getcwd())}/cameras_road_cond_table.json", indent=4)
    road_cond_db = TinyDB(f"{os.path.dirname(os.getcwd())}/road_cond_table.json", indent=4)
    for cam in cameras:
        closest_road_cond, closest_coord, min_distance = find_closest_road_condition(road_cond_db, cam["Latitude"], cam["Longitude"])
        cameras_db.insert({
            "cam_id": cam["Id"], 
            "lat": cam["Latitude"], 
            "long": cam["Longitude"], 
            "closest_road_condition": closest_road_cond, 
            "road_cond_lat": closest_coord[0], 
            "road_cond_long": closest_coord[1]})
