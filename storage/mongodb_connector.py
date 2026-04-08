import json
import os
from config.settings import DATABASE_NAME, COLLECTION_NAME

DATA_FILE = f"{DATABASE_NAME}_{COLLECTION_NAME}.json"

class MongoDBConnector:
    def __init__(self):
        if not os.path.exists(DATA_FILE):
            with open(DATA_FILE, 'w') as f:
                json.dump([], f)

    def insert_data(self, data):
        with open(DATA_FILE, 'r') as f:
            data_list = json.load(f)
        data_list.append(data)
        with open(DATA_FILE, 'w') as f:
            json.dump(data_list, f)

    def get_data(self, query=None):
        with open(DATA_FILE, 'r') as f:
            data_list = json.load(f)
        return data_list

    def close(self):
        pass  # No-op for file-based