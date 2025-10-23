import math
import gurobipy as gp
from gurobipy import GRB
from gurobipy import nlfunc

with gp.Env() as env, gp.Model(env=env) as model:

    r = model.addVar(name="r", ub=1)
    h = model.addVar(name="h", ub=1)
    R = model.addVar(name="R", ub=1)
    S = model.addVar(name="S", lb=1, ub=1)
    V = model.addVar(name="V")

    model.setObjective(V, GRB.MAXIMIZE)
    model.addConstr(S ==
        math.pi * r**2 +
        math.pi * (R + r) * nlfunc.sqrt((R - r)**2 + h**2)
    )
    model.addConstr(V ==
        math.pi * h / 3 * (R**2 + R*r + r**2)
    )

    model.optimize()
    assert model.status == GRB.OPTIMAL
    print(f"r = {r.X}, h = {h.X}, R={R.X}")