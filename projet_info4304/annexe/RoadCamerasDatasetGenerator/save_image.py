from abc import ABC, abstractmethod
import boto3
from botocore.exceptions import ClientError
import logging
import os

from utils import get_keys_path

CAMERA_IMGS_FOLDER = "camera_images"
S3_BUCKET_NAME = "road-cameras-dataset"
S3_CLIENT = None
LOGGER = logging.getLogger("cameras_dataset")

class SaveImage(ABC):
    @abstractmethod
    def save_image(self):
        pass
 
class SaveImageToAWS(SaveImage):

    def set_up_client(self):
        global S3_CLIENT
        if not S3_CLIENT:
            with open(get_keys_path("s3_keys.txt"), "r") as file:
                for idx, line in enumerate(file):
                    stripped_line = line.strip()
                    if idx==0:
                        self.access_key = stripped_line
                    elif idx==1:
                        self.secret_key = stripped_line
            S3_CLIENT = boto3.client(
                's3',
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key
            )

    def save_image(self, camera_string_id, image_type, timestamp, content):
        self.set_up_client()
        object_name = f"{camera_string_id}/{camera_string_id}_{timestamp}.{image_type}"
        try:
            response = S3_CLIENT.put_object(Body=content, Bucket=S3_BUCKET_NAME, Key=object_name)
        except ClientError as e:
            LOGGER.error(e)
  
class SaveImageToDisk(SaveImage):

    def save_image(self, camera_string_id, image_type, timestamp, content):
        folder_path = f"{CAMERA_IMGS_FOLDER}/{camera_string_id}"
        if not os.path.isdir(folder_path):
            os.mkdir(folder_path)
        with open(f"{folder_path}/{camera_string_id}_{timestamp}.{image_type}", 'wb') as outfile:
            outfile.write(content)

def save_image_factory(destination):
    if destination == "aws":
        return SaveImageToAWS()
    elif destination == "disk":
        return SaveImageToDisk()