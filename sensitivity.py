import matplotlib.pyplot as plt
import pandas as pd
from main import solve_model, L, pulp

# Sensitivity Analysis: Demand

def sensitivity_analysis():
    results = []

    # Start demand at 800 and increase by 100 for each run
    for increment in range(0, 1001, 100):  # From 0 to 1000 (inclusive) in steps of 100
        # Update demand
        for d in L.keys():
            L[d] = 800 + increment

        # Solve the model
        solve_model(L)

        # Collect results
        total_demand = sum(L.values())
        objective_value = pulp.value(prob.objective)
        results.append((total_demand, objective_value))

    # Create a DataFrame for the results
    df = pd.DataFrame(results, columns=["Total Demand", "Objective Value"])

    # Output the table
    print("\n=== Sensitivity Analysis Results ===")
    print(df)

    # Plot the results
    plt.figure(figsize=(10, 6))
    plt.plot(df["Total Demand"], df["Objective Value"], marker="o", linestyle="-", color="b")
    plt.title("Sensitivity Analysis: Total Demand vs Objective Value")
    plt.xlabel("Total Demand")
    plt.ylabel("Objective Value")
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    sensitivity_analysis()
