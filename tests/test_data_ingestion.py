import unittest
from data_ingestion.kafka_producer import generate_sample_data

class TestDataIngestion(unittest.TestCase):
    def test_generate_sample_data(self):
        data = generate_sample_data()
        self.assertIn('timestamp', data)
        self.assertIn('sensor_id', data)
        self.assertIn('value', data)
        self.assertIn('source', data)

if __name__ == '__main__':
    unittest.main()