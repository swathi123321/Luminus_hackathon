from ml_models.model import ModelTrainer
from storage.mongodb_connector import MongoDBConnector
from config.settings import RETRAIN_THRESHOLD
import numpy as np

def retrain_model():
    connector = MongoDBConnector()
    data = connector.get_data()
    connector.close()

    if len(data) < RETRAIN_THRESHOLD:
        return

    # Prepare data
    X = np.array([d['value'] for d in data]).reshape(-1, 1)
    y = np.array([d['value'] * 1.1 for d in data])  # Dummy target

    trainer = ModelTrainer()
    trainer.train(X, y)
    trainer.save_model()
    print("Model retrained and saved.")

if __name__ == "__main__":
    retrain_model()