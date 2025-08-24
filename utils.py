
import pandas as pd
import matplotlib.pyplot as plt
from io import StringIO
from optimization import evaluate_cost

def load_data(file):
    """Load data from a CSV file."""
    data = pd.read_csv(file)

    # Ensure required columns exist
    required_columns = ['id', 'name', 'price', 'weight']
    for col in required_columns:
        if col not in data.columns:
            raise ValueError(f"Missing required column: {col}")

    # Convert 'price' and 'weight' columns to numeric, replacing any non-numeric values with NaN
    data['price'] = pd.to_numeric(data['price'], errors='coerce')
    data['weight'] = pd.to_numeric(data['weight'], errors='coerce')

    # Remove any rows with NaN values
    data = data.dropna()

    return data

def plot_shipment_costs(shipments):
    """Create a bar chart of shipment costs."""
    costs = [evaluate_cost(shipment) for shipment in shipments]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(1, len(costs) + 1), costs)
    ax.set_xlabel("Shipment")
    ax.set_ylabel("Cost ($)")
    ax.set_title("Costs per Shipment")
    return fig
