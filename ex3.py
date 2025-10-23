import numpy as np
import gurobipy as gp
from gurobipy import GRB


def generate_knapsack(num_items):
    # Fix seed value
    rng = np.random.default_rng(seed=0)
    # Item values, weights
    values = rng.uniform(low=1, high=25, size=num_items)
    weights = rng.uniform(low=5, high=100, size=num_items)
    # Knapsack capacity
    capacity = 0.7 * weights.sum()
    return values, weights, capacity


def solve_knapsack_model(values, weights, capacity):
    num_items = len(values)

    # Turn numpy arrays to Python dicts indexed from 1..n (keys must match across dicts)
    r = {i: float(v) for i, v in enumerate(values, start=1)}
    c = {i: float(w) for i, w in enumerate(weights, start=1)}

    with gp.Env() as env:
        with gp.Model(name="knapsack", env=env) as model:
            # Decision variables: x[i] in {0,1}
            x = model.addVars(r.keys(), vtype=GRB.BINARY, name="x")

            # Objective: maximize sum_i r[i] * x[i]
            # Use tupledict.prod() as requested
            model.setObjective(x.prod(r), GRB.MAXIMIZE)

            # Capacity constraint: sum_i c[i] * x[i] <= C
            model.addConstr(x.prod(c) <= capacity, name="capacity")

            model.optimize()

            # Collect solution
            if model.status == GRB.OPTIMAL or model.status == GRB.INTERRUPTED and model.SolCount > 0:
                obj = model.objVal
                chosen = [i for i in r.keys() if x[i].X > 0.5]
                total_weight = sum(c[i] for i in chosen)
                print(f"Objective value: {obj:.6f}")
                print(f"Chosen items: {len(chosen)} out of {num_items}")
                print(f"Total weight used: {total_weight:.6f} / {capacity:.6f}")
                # Return useful artifacts
                return obj, chosen, x
            else:
                print("No feasible solution found.")
                return None, [], x


# Example run
data = generate_knapsack(10000)
solve_knapsack_model(*data)

