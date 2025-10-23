import math
import os
import gurobipy as gp
from gurobipy import GRB, nlfunc as nl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------
L1, L2 = 1.0, 0.8             # Longueurs des bras
x_star, y_star = 1.20, 0.60   # Position cible
xo, yo, r = 0.50, 0.00, 0.20  # Obstacle (cercle à éviter)

# Bornes angulaires (radians)
theta1_min, theta1_max = -math.pi, math.pi
theta2_min, theta2_max = -0.75 * math.pi, 0.75 * math.pi

# ---------------------------------------------------------------------
# Modèle Gurobi
# ---------------------------------------------------------------------
m = gp.Model("robot_arm_nlfunc")

# Variables de décision (angles)
theta1 = m.addVar(lb=theta1_min, ub=theta1_max, name="theta1")
theta2 = m.addVar(lb=theta2_min, ub=theta2_max, name="theta2")

# Points intermédiaires (coordonnées cartésiennes)
x = m.addVar(lb=-GRB.INFINITY, name="x")
y = m.addVar(lb=-GRB.INFINITY, name="y")
xm = m.addVar(lb=-GRB.INFINITY, name="xm")
ym = m.addVar(lb=-GRB.INFINITY, name="ym")

# ---------------------------------------------------------------------
# Expressions trigonométriques non linéaires
# ---------------------------------------------------------------------
c1 = nl.cos(theta1)
s1 = nl.sin(theta1)
th12 = theta1 + theta2
c12 = nl.cos(th12)
s12 = nl.sin(th12)

# ---------------------------------------------------------------------
# Cinématique directe du bras
# ---------------------------------------------------------------------
m.addConstr(x == L1 * c1 + L2 * c12, name="x_def")
m.addConstr(y == L1 * s1 + L2 * s12, name="y_def")
m.addConstr(xm == 0.5 * L1 * c1, name="xm_def")
m.addConstr(ym == 0.5 * L1 * s1, name="ym_def")

# ---------------------------------------------------------------------
# Contrainte : éviter l'obstacle circulaire
# ---------------------------------------------------------------------
m.addQConstr((xm - xo) ** 2 + (ym - yo) ** 2 >= r ** 2, name="mid_outside")

# ---------------------------------------------------------------------
# Objectif : atteindre la cible
# ---------------------------------------------------------------------
obj = (x - x_star) ** 2 + (y - y_star) ** 2
m.setObjective(obj, GRB.MINIMIZE)

# ---------------------------------------------------------------------
# Paramètres solveur
# ---------------------------------------------------------------------
m.Params.NonConvex = 2      # Autorise les contraintes non convexes
m.Params.OutputFlag = 1     # Mets à 0 pour cacher les logs

# ---------------------------------------------------------------------
# Résolution
# ---------------------------------------------------------------------
m.optimize()

# ---------------------------------------------------------------------
# Résultats
# ---------------------------------------------------------------------
sol = None
if m.Status == GRB.OPTIMAL:
    sol = {
        "theta1": theta1.X,
        "theta2": theta2.X,
        "x": x.X,
        "y": y.X,
        "xm": xm.X,
        "ym": ym.X,
        "obj": m.ObjVal,
    }
    print("\n✅ Optimal objective:", m.ObjVal)
    print(sol)
else:
    print("❌ Optimization status:", m.Status)

# ---------------------------------------------------------------------
# Fonction d'affichage du bras robot
# ---------------------------------------------------------------------
def draw_arm(ax, L1, L2, th1, th2, xo, yo, r, x_star, y_star, title):
    x1 = L1 * math.cos(th1)
    y1 = L1 * math.sin(th1)
    x2 = x1 + L2 * math.cos(th1 + th2)
    y2 = y1 + L2 * math.sin(th1 + th2)

    # Liens du bras
    ax.plot([0, x1], [0, y1], linewidth=3)
    ax.plot([x1, x2], [y1, y2], linewidth=3)
    ax.scatter([0, x1, x2], [0, y1, y2], s=40, zorder=5)

    # Obstacle (cercle)
    t = [i * 2 * math.pi / 300 for i in range(301)]
    cx = [xo + r * math.cos(tt) for tt in t]
    cy = [yo + r * math.sin(tt) for tt in t]
    ax.plot(cx, cy, linewidth=2, color="red")

    # Cible
    ax.scatter([x_star], [y_star], marker='x', s=80, color="green")

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(-0.5, L1 + L2 + 0.2)
    ax.set_ylim(-0.5, L1 + L2 + 0.2)
    ax.grid(True, linestyle=':')
    ax.set_title(title)

# ---------------------------------------------------------------------
# Sauvegarde de la figure
# ---------------------------------------------------------------------
if sol is not None:
    fig, ax = plt.subplots(figsize=(6, 6))
    draw_arm(ax, L1, L2, sol['theta1'], sol['theta2'], xo, yo, r,
             x_star, y_star, title=f"Robot Arm (nlfunc)\nobj={sol['obj']:.4g}")

    # Crée le dossier images au bon endroit (proche du script)
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, "images")
    os.makedirs(out_dir, exist_ok=True)

    # Sauvegarde de la figure
    out_path = os.path.join(out_dir, "robot-arm.png")
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"\n🖼 Image enregistrée : {out_path}")
else:
    print("\n⚠️  Aucun résultat à afficher.")
