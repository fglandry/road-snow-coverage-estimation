from fastapi import FastAPI
from maria_db import connect_to_maria_db
import uvicorn

app = FastAPI()


@app.get("/{ts1}/{ts2}")
async def getImages(ts1, ts2):

    ts1 = str(ts1)
    ts2 = str(ts2)
    print(ts1)
    print(ts2)

    conn = connect_to_maria_db()
    with conn:
        with conn.cursor() as cursor:
            #sql = "SELECT `cam_id`, `timestamp` FROM `cameras` WHERE `timestamp` > %s AND `timestamp` < %s"
            sql = "SELECT `cam_id`, `timestamp` FROM `cameras` WHERE `timestamp` > %s AND `timestamp` < %s AND `id` IN (SELECT `cam_id` from `cameras_road_cond` WHERE `road_cond_id` IN(SELECT `id` from `road_conditions` WHERE (`road_cond`='Snow packed' OR `road_cond`='Partly snow packed' OR `road_cond`='Partly snow covered' OR `road_cond`='Snow covered' OR `road_cond`='Partly ice covered' OR `road_cond`='Ice covered'))) AND `is_day`=1;"
            cursor.execute(sql, (ts1, ts2))
            result = cursor.fetchall()
            return result

if __name__ == "__main__":
    #uvicorn.run(app, host='18.206.155.196',  port=8080)
    uvicorn.run(app, host='0.0.0.0',  port=8080)

        
