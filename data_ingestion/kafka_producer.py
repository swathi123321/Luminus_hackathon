import csv
import json
import os
import random
import time
from datetime import datetime

from config.settings import (
    DATASET_PATH,
    KAFKA_BROKERS,
    STREAM_INTERVAL_SECONDS,
    TOPIC_NAME,
)

REGION_SENSOR_IDS = {
    'north': 1,
    'south': 2,
    'east': 3,
    'west': 4,
}


def generate_sample_data():
    """Generate sample data for simulation fallback."""
    return {
        'timestamp': time.time(),
        'sensor_id': random.randint(1, 10),
        'value': random.uniform(0, 100),
        'source': 'sensor'
    }


def _parse_timestamp(value):
    if value is None or value == '':
        return time.time()

    if isinstance(value, (int, float)):
        return float(value)

    try:
        return float(value)
    except (TypeError, ValueError):
        pass

    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return time.time()


def _normalize_record(row):
    """Normalize sensor/business rows to the schema expected by downstream processing."""
    # Existing sensor schema.
    if row.get('sensor_id') is not None and row.get('value') is not None:
        return {
            'timestamp': _parse_timestamp(row.get('timestamp')),
            'sensor_id': int(row.get('sensor_id', 0)),
            'value': float(row.get('value', 0.0)),
            'source': row.get('source', 'dataset'),
        }

    # Business sales schema.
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
    """
    Load records from CSV/JSON dataset.
    Required columns/keys: sensor_id, value.
    Optional: timestamp, source.
    """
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


def stream_dataset(producer, records):
    for row in records:
        producer.send(TOPIC_NAME, row)
        print(f"Sent dataset row: {row}")
        time.sleep(STREAM_INTERVAL_SECONDS)


def main():
    from kafka import KafkaProducer
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BROKERS,
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )

    dataset_records = load_dataset_records()
    if dataset_records:
        print(f"Loaded {len(dataset_records)} records from dataset: {DATASET_PATH}")
        while True:
            stream_dataset(producer, dataset_records)

    print(f"Dataset not found at '{DATASET_PATH}'. Falling back to generated sample data.")
    while True:
        data = generate_sample_data()
        producer.send(TOPIC_NAME, data)
        print(f"Sent data: {data}")
        time.sleep(STREAM_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
