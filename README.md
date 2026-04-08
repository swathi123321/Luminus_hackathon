# Luminus Hackathon Pipeline

## Goal 1: Step-by-Step CSV Pipeline (Flask)

### Steps implemented
1. Data Input: Upload CSV from browser (Frontend -> Flask backend)
2. Data Cleaning: Remove nulls and fix formats using Pandas
3. Data Analysis: Total sales, top products, region-wise sales
4. Prediction: Next-day sales using Linear Regression
5. Insight Generation: Rule-based text insights
6. Visualization: Charts rendered via Flask templates

### Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start Flask app:
   ```bash
   python app.py
   ```
3. Open browser:
   - `http://127.0.0.1:5000`

### API usage (backend connection)
Health check:
```bash
curl http://127.0.0.1:5000/api/health
```

Run pipeline with CSV:
```bash
curl -X POST -F "csv_file=@data/real_sensor_data.csv" http://127.0.0.1:5000/api/pipeline
```

The pipeline API response includes `report.download_url` for downloading a JSON report.

### CSV format expected
`Order_Date,Region,Category,Product_Name,Sales,Profit,Quantity`

Example file is available at:
- `data/real_sensor_data.csv`

## Other Components
- `real_time_processing/spark_streaming.py`: Kafka/dataset replay processing flow
- `data_ingestion/kafka_producer.py`: Kafka producer with dataset support
- `ui/dashboard.py`: Existing Streamlit dashboard
