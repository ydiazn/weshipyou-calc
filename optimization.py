
import random
import time
import math
from typing import List, Dict, Tuple
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
#import seaborn as sns

# Instruction header
"""
# Product Shipment Optimization App

This Streamlit app optimizes the grouping of products into shipments to minimize total shipping costs.
Upload a CSV file with product data (id, name, price, weight), define optimization parameters,
and run the selected algorithm to find the optimal shipment grouping.

To run this app, use: `streamlit run app.py`
"""

def evaluate_cost(shipment: pd.DataFrame) -> float:
    """
    Evaluate the cost of a shipment.
    """
    total_weight = shipment['weight'].sum()
    if pd.isna(total_weight):
        total_weight = 0
    return 10 + 0.5 * float(total_weight)  # Base cost of $10 plus $0.5 per weight unit

def generate_greedy_solution(products: pd.DataFrame) -> List[pd.DataFrame]:
    """
    Generate a greedy solution by adding products to the current shipment
    until adding a new product increases the cost.
    """
    shipments = []
    current_shipment = pd.DataFrame(columns=products.columns)

    for _, product in products.iterrows():
        new_shipment = current_shipment.append(product)
        if evaluate_cost(new_shipment) > evaluate_cost(current_shipment) + evaluate_cost(pd.DataFrame([product])):
            shipments.append(current_shipment)
            current_shipment = pd.DataFrame([product])
        else:
            current_shipment = new_shipment

    if not current_shipment.empty:
        shipments.append(current_shipment)

    return shipments

def generate_random_solution(products: pd.DataFrame) -> List[pd.DataFrame]:
    """Generate a random solution by randomly assigning products to shipments."""
    num_shipments = random.randint(1, len(products))
    shipments = [pd.DataFrame(columns=products.columns) for _ in range(num_shipments)]

    for _, product in products.iterrows():
        shipment_index = random.randint(0, num_shipments - 1)
        shipments[shipment_index] = shipments[shipment_index].append(product)

    return [shipment for shipment in shipments if not shipment.empty]

def crossover(solution1: List[pd.DataFrame], solution2: List[pd.DataFrame]) -> List[pd.DataFrame]:
    """Perform crossover between two solutions."""
    new_solution = []
    for s1, s2 in zip(solution1, solution2):
        if random.random() < 0.5:
            new_solution.append(s1)
        else:
            new_solution.append(s2)
    return new_solution

def mutate(solution: List[pd.DataFrame], products: pd.DataFrame) -> List[pd.DataFrame]:
    """Perform mutation on a solution by randomly moving products between shipments."""
    if len(solution) <= 1:
        return solution

    for _ in range(int(len(products) * 0.1)):  # Mutate 10% of products
        from_shipment = random.choice(solution)
        to_shipment = random.choice(solution)
        if not from_shipment.empty and from_shipment is not to_shipment:
            product = from_shipment.sample(1)
            from_shipment = from_shipment.drop(product.index)
            to_shipment = to_shipment.append(product)

    return [shipment for shipment in solution if not shipment.empty]

def optimize(products: pd.DataFrame, algorithm: str, iterations: int) -> Tuple[List[pd.DataFrame], float, float, Dict]:
    """Main optimization function."""
    start_time = time.time()
    best_solution = None
    best_cost = float('inf')
    best_iteration = 0

    if algorithm == "Greedy":
        best_solution = generate_greedy_solution(products)
        best_cost = sum(evaluate_cost(shipment) for shipment in best_solution)
        best_iteration = 1
    elif algorithm == "Genetic Algorithm":
        population_size = 50
        population = [generate_random_solution(products) for _ in range(population_size)]

        for i in range(iterations):
            for solution in population:
                cost = sum(evaluate_cost(shipment) for shipment in solution)
                if cost < best_cost:
                    best_solution = solution
                    best_cost = cost
                    best_iteration = i + 1

            new_population = []
            for _ in range(population_size):
                parent1, parent2 = random.sample(population, 2)
                child = crossover(parent1, parent2)
                child = mutate(child, products)
                new_population.append(child)

            population = new_population
    elif algorithm == "Simulated Annealing":
        current_solution = generate_random_solution(products)
        current_cost = sum(evaluate_cost(shipment) for shipment in current_solution)
        temperature = 1.0
        cooling_rate = 0.995

        for i in range(iterations):
            new_solution = mutate(current_solution, products)
            new_cost = sum(evaluate_cost(shipment) for shipment in new_solution)

            if new_cost < current_cost or random.random() < math.exp((current_cost - new_cost) / temperature):
                current_solution = new_solution
                current_cost = new_cost

            if current_cost < best_cost:
                best_solution = current_solution
                best_cost = current_cost
                best_iteration = i + 1

            temperature *= cooling_rate

    # Calculate baseline cost (one product per shipment)
    baseline_cost = sum(evaluate_cost(pd.DataFrame([product])) for _, product in products.iterrows())

    convergence_time = time.time() - start_time
    stats = {
        "best_iteration": best_iteration,
        "convergence_time": convergence_time
    }

    return best_solution, best_cost, baseline_cost, stats

# Streamlit UI
st.title("Product Shipment Optimization")

# File upload
uploaded_file = st.file_uploader("Upload a CSV file with products (id, name, price, weight)", type="csv")

if uploaded_file is not None:
    products = pd.read_csv(uploaded_file)
    st.write("Uploaded Products:")
    st.dataframe(products)

    # Parameters
    st.sidebar.header("Optimization Parameters")
    algorithm = st.sidebar.selectbox("Select Algorithm", ["Greedy", "Genetic Algorithm", "Simulated Annealing"])
    iterations = st.sidebar.slider("Number of Iterations", min_value=10, max_value=1000, value=100)

    if st.sidebar.button("Run Optimization"):
        with st.spinner("Running optimization..."):
            best_solution, best_cost, baseline_cost, stats = optimize(products, algorithm, iterations)

        # Results
        st.header("Optimization Results")

        # Display shipments
        st.subheader("Shipment Groupings")
        for i, shipment in enumerate(best_solution):
            st.write(f"Shipment {i+1}:")
            st.dataframe(shipment)

        # Cost comparison
        st.subheader("Cost Analysis")
        col1, col2, col3 = st.columns(3)
        col1.metric("Best Solution Cost", f"${best_cost:.2f}")
        col2.metric("Baseline Cost", f"${baseline_cost:.2f}")
        col3.metric("Savings", f"${baseline_cost - best_cost:.2f}")

        # Statistics
        st.subheader("Statistics")
        st.write(f"Best iteration: {stats['best_iteration']}")
        st.write(f"Convergence time: {stats['convergence_time']:.2f} seconds")

        # Visualization
        st.subheader("Cost Breakdown")
        shipment_costs = [evaluate_cost(shipment) for shipment in best_solution]
        shipment_names = [f"Shipment {i+1}" for i in range(len(shipment_costs))]

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(shipment_names, shipment_costs, color='skyblue')
        ax.set_ylabel('Cost ($)')
        ax.set_title('Shipment Costs')
        ax.set_xticklabels(shipment_names, rotation=45)

        # Add value labels on bars
        for bar, cost in zip(bars, shipment_costs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   f'${cost:.2f}', ha='center', va='bottom')

        st.pyplot(fig)

        # Baseline visualization
        st.subheader("Baseline vs Best Solution")
        baseline_costs = [evaluate_cost(pd.DataFrame([product])) for _, product in products.iterrows()]
        baseline_names = [f"Product {i+1}" for i in range(len(baseline_costs))]

        fig2, ax2 = plt.subplots(figsize=(10, 6))
        x = range(len(baseline_costs))
        ax2.bar(x, baseline_costs, alpha=0.7, label='Baseline (1 product/shipment)', color='lightcoral')
        ax2.bar(range(len(shipment_costs)), shipment_costs, alpha=0.7, label='Optimized', color='lightgreen')
        ax2.set_xlabel('Products/Shipment')
        ax2.set_ylabel('Cost ($)')
        ax2.set_title('Cost Comparison: Baseline vs Optimized')
        ax2.legend()
        st.pyplot(fig2)
else:
    st.info("Please upload a CSV file to begin optimization.")
