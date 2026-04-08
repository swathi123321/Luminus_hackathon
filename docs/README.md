# Autonomous Analytics System

## Overview
This is a real-time autonomous analytics system that processes large datasets, derives insights, and provides actionable recommendations.

## Setup
1. Start services: `docker-compose up -d`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the producer: `python data_ingestion/kafka_producer.py`
4. Run the consumer/processing: `python real_time_processing/spark_streaming.py`
5. Run the dashboard: `streamlit run ui/dashboard.py`

## Architecture
- Data Ingestion: Kafka
- Processing: Spark Streaming
- Storage: MongoDB
- ML: TensorFlow
- UI: Streamlit

## Testing
Run tests: `python -m unittest discover tests/`
See testing_plan.md for details.