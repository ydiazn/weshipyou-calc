
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from io import StringIO
from optimization import optimize, evaluate_cost
from utils import load_data, plot_shipment_costs

st.set_page_config(page_title="Shipment Optimization App", layout="wide")

st.title("Shipment Optimization App")

st.sidebar.header("Upload Data")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    data = load_data(uploaded_file)
    st.sidebar.success("Data loaded successfully!")

    st.sidebar.header("Optimization Parameters")
    algorithm = st.sidebar.selectbox("Select Algorithm", ["Greedy", "Genetic Algorithm", "Simulated Annealing"])
    iterations = st.sidebar.slider("Number of Iterations", 10, 10000, 1000)

    if st.sidebar.button("Run Optimization"):
        with st.spinner("Optimizing shipments..."):
            optimal_shipments, total_cost, baseline_cost, stats = optimize(data, algorithm, iterations)

        st.success("Optimization complete!")

        st.header("Optimization Results")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Optimal Grouping")
            for i, shipment in enumerate(optimal_shipments):
                st.write(f"Shipment {i+1}:")
                st.dataframe(shipment)

        with col2:
            st.subheader("Cost Comparison")
            st.write(f"Total Optimized Cost: ${total_cost:.2f}")
            st.write(f"Baseline Cost: ${baseline_cost:.2f}")
            st.write(f"Cost Reduction: {((baseline_cost - total_cost) / baseline_cost) * 100:.2f}%")

        st.subheader("Shipment Costs Visualization")
        fig = plot_shipment_costs(optimal_shipments)
        st.pyplot(fig)

        st.subheader("Optimization Statistics")
        st.write(f"Algorithm: {algorithm}")
        st.write(f"Iterations: {iterations}")
        st.write(f"Best solution found at iteration: {stats['best_iteration']}")
        st.write(f"Convergence time: {stats['convergence_time']:.2f} seconds")

else:
    st.info("Please upload a CSV file to begin.")

st.sidebar.markdown("---")
st.sidebar.markdown("""
## How to use this app:
1. Upload a CSV file with columns: id, name, price, weight
2. Set optimization parameters
3. Click "Run Optimization"
4. View results and visualizations
""")

st.sidebar.markdown("---")
st.sidebar.markdown("To run this app: `streamlit run app.py`")
