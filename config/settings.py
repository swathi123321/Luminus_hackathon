# Configuration settings for the Autonomous Analytics System

# Kafka settings
KAFKA_BROKERS = ['localhost:9092']
TOPIC_NAME = 'analytics_data'

# MongoDB settings
MONGO_URI = 'mongodb://localhost:27017/'
DATABASE_NAME = 'analytics_db'
COLLECTION_NAME = 'processed_data'

# Spark settings
SPARK_MASTER = 'local[*]'

# ML settings
MODEL_PATH = 'ml_models/saved_model'
RETRAIN_THRESHOLD = 1000  # Retrain after 1000 new samples

# UI settings
UI_PORT = 8501

# Dataset settings
DATASET_PATH = 'data/real_sensor_data.csv'
STREAM_INTERVAL_SECONDS = 1
