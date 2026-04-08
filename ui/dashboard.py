import streamlit as st
from storage.mongodb_connector import MongoDBConnector

def main():
    st.title("Autonomous Analytics Dashboard")

    connector = MongoDBConnector()
    data = connector.get_data()
    connector.close()

    if data:
        st.subheader("Recent Data")
        st.json(data[-10:])  # Show last 10

        # Simple visualization (placeholder)
        st.subheader("Simple Stats")
        values = [d['value'] for d in data]
        if values:
            st.write(f"Average value: {sum(values)/len(values):.2f}")
            st.write(f"Max value: {max(values):.2f}")
            st.write(f"Min value: {min(values):.2f}")

        # Predictions (placeholder)
        st.subheader("Predictions")
        st.write("Model predictions will be displayed here.")
    else:
        st.write("No data available yet.")

if __name__ == "__main__":
    main()