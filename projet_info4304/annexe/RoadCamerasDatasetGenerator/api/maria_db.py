import pymysql.cursors

# With PyMySQL Library
def connect_to_maria_db():
    connection = pymysql.connect(
        host='localhost',
        user='info',
        password='roadcameras',
        database='projet_info4304',
        port=3306,
        cursorclass=pymysql.cursors.DictCursor)
    return connection

'''
def connect_to_maria_db():
    try:
        conn = mariadb.connect(
            user="info",
            password="roadcameras",
            host="localhost",
            port=3306,
            database="projet_info4304"

        )
    except mariadb.Error as e:
        print(f"Error connecting to MariaDB Platform: {e}")
        sys.exit(1)

    # Get Cursor
    cur = conn.cursor()
    return cur
'''