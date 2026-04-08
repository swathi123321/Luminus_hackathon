import argparse
import csv
import json
import os
import time
from datetime import datetime

import numpy as np

from storage.mongodb_connector import MongoDBConnector
from ml_models.model import ModelTrainer
from config.settings import (
    DATASET_PATH,
    KAFKA_BROKERS,
    RETRAIN_THRESHOLD,
    STREAM_INTERVAL_SECONDS,
    TOPIC_NAME,
)

REGION_SENSOR_IDS = {
    'north': 1,
    'south': 2,
    'east': 3,
    'west': 4,
}


def process_data(data):
    # Store in MongoDB
    connector = MongoDBConnector()
    connector.insert_data(data)
    connector.close()

    # Check for retraining
    connector = MongoDBConnector()
    all_data = connector.get_data()
    if len(all_data) % RETRAIN_THRESHOLD == 0 and len(all_data) > 0:
        # Retrain model
        X = np.array([d['value'] for d in all_data]).reshape(-1, 1)
        y = np.array([d['value'] * 1.1 for d in all_data])  # Dummy prediction target
        trainer = ModelTrainer()
        trainer.train(X, y)
        trainer.save_model()
        print("Model retrained.")
    connector.close()


def _parse_timestamp(value):
    if value is None or value == '':
        return time.time()
    try:
        return float(value)
    except (TypeError, ValueError):
        try:
            return datetime.fromisoformat(str(value)).timestamp()
        except ValueError:
            return time.time()


def _normalize_record(row):
    if row.get('sensor_id') is not None and row.get('value') is not None:
        return {
            'timestamp': _parse_timestamp(row.get('timestamp')),
            'sensor_id': int(row.get('sensor_id', 0)),
            'value': float(row.get('value', 0.0)),
            'source': row.get('source', 'dataset'),
        }

    if row.get('Sales') is not None and row.get('Order_Date') is not None:
        region = str(row.get('Region', '')).strip().lower()
        category = str(row.get('Category', '')).strip()
        product = str(row.get('Product_Name', '')).strip()
        return {
            'timestamp': _parse_timestamp(row.get('Order_Date')),
            'sensor_id': REGION_SENSOR_IDS.get(region, 0),
            'value': float(row.get('Sales', 0.0)),
            'source': f"{category}:{product}" if category or product else 'sales_dataset',
            'region': row.get('Region'),
            'category': row.get('Category'),
            'product_name': row.get('Product_Name'),
            'profit': float(row.get('Profit', 0.0)) if row.get('Profit') not in (None, '') else 0.0,
            'quantity': int(float(row.get('Quantity', 0))) if row.get('Quantity') not in (None, '') else 0,
        }

    return None


def load_dataset_records(dataset_path=DATASET_PATH):
    if not os.path.exists(dataset_path):
        return []

    _, extension = os.path.splitext(dataset_path.lower())
    records = []

    if extension == '.csv':
        with open(dataset_path, newline='', encoding='utf-8') as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                normalized = _normalize_record(row)
                if normalized:
                    records.append(normalized)
    elif extension in ('.json', '.jsonl'):
        with open(dataset_path, 'r', encoding='utf-8') as json_file:
            data = json.load(json_file)
            if isinstance(data, dict):
                data = [data]
            for row in data:
                if isinstance(row, dict):
                    normalized = _normalize_record(row)
                    if normalized:
                        records.append(normalized)

    return records


def run_kafka_stream():
    from kafka import KafkaConsumer

    consumer = KafkaConsumer(
        TOPIC_NAME,
        bootstrap_servers=KAFKA_BROKERS,
        auto_offset_reset='earliest',
        enable_auto_commit=True,
        group_id='processing_group',
        value_deserializer=lambda x: json.loads(x.decode('utf-8'))
    )

    print("Starting real-time processing from Kafka...")
    for message in consumer:
        data = message.value
        print(f"Processing: {data}")
        process_data(data)


def run_dataset_stream(loop_forever=False):
    records = load_dataset_records()
    if not records:
        raise FileNotFoundError(f"Dataset not found or empty: {DATASET_PATH}")

    print(f"Starting dataset replay mode from '{DATASET_PATH}' ({len(records)} rows)...")
    while True:
        for data in records:
            print(f"Processing dataset row: {data}")
            process_data(data)
            time.sleep(STREAM_INTERVAL_SECONDS)
        if not loop_forever:
            break


def main():
    parser = argparse.ArgumentParser(description="Real-time processing pipeline")
    parser.add_argument(
        "--dataset",
        action="store_true",
        help="Replay records from configured DATASET_PATH instead of Kafka",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="When using --dataset, continuously replay dataset rows",
    )
    args = parser.parse_args()

    if args.dataset:
        run_dataset_stream(loop_forever=args.loop)
    else:
        run_kafka_stream()


if __name__ == "__main__":
    main()
