import json
from config.settings import KAFKA_BROKERS, TOPIC_NAME

def main():
    from kafka import KafkaConsumer
    consumer = KafkaConsumer(
        TOPIC_NAME,
        bootstrap_servers=KAFKA_BROKERS,
        auto_offset_reset='earliest',
        enable_auto_commit=True,
        group_id='analytics_group',
        value_deserializer=lambda x: json.loads(x.decode('utf-8'))
    )

    for message in consumer:
        data = message.value
        print(f"Received data: {data}")
        # Here, send to processing or storage
        process_data(data)

def process_data(data):
    # Placeholder for processing
    pass

if __name__ == "__main__":
    main()