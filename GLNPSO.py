import pulp
import networkx as nx
import matplotlib.pyplot as plt
import random
import numpy as np
import time
import copy
import matplotlib.patches as mpatches
import multiprocessing
import os
from scipy.spatial import distance

# --- [Problem Data - Keep As Is] ---
# 1. INDEX SETS (fixed)
P = [f"P{i}" for i in range(1,9)]       # Procurement sites P1–P8
B = [f"B{i}" for i in range(1,16)]      # Potential Base silo locations B1–B15
F = [f"F{i}" for i in range(1,16)]      # Potential Field silo locations F1–F15
R = [f"R{i}" for i in range(1,6)]       # Regional warehouse locations R1–R5
D = [f"D{i}" for i in range(1,5)]       # Destination warehouse locations D1–D4
T = [1] # Single time period
H = ["small", "medium", "large"]       # Base silo sizes
J = ["small", "medium", "large"]       # Field silo sizes

# 2. DEMAND & SUPPLY 
A = { # Supply at P for t
("P1",1):800, ("P1",2):650, ("P1",3):620, ("P2",1):750, ("P2",2):730, ("P2",3):710,
("P3",1):700, ("P3",2):780, ("P3",3):820, ("P4",1):950, ("P4",2):590, ("P4",3):610,
("P5",1):870, ("P5",2):690, ("P5",3):710, ("P6",1):820, ("P6",2):840, ("P6",3):860,
("P7",1):750, ("P7",2):770, ("P7",3):790, ("P8",1):700, ("P8",2):920, ("P8",3):880,
}
L = { # Demand at D for t
("D1",1):1600, ("D1",2):470, ("D1",3):490, ("D2",1):800, ("D2",2):540, ("D2",3):560,
("D3",1):1600, ("D3",2):650, ("D3",3):670, ("D4",1):1700, ("D4",2):740, ("D4",3):760,
}

# 3. STORAGE CAPACITY PARAMETERS
cbh = { (b,h): (1000 if h=="small" else 1500 if h=="medium" else 2000) for b in B for h in H } # Capacity base b size h
cfj = { (f,j): ( 2000 if j=="small" else 2500 if j=="medium" else 3800) for f in F for j in J } # Capacity field f size j
cr  = { r: 1500 for r in R } # Capacity regional r

# 4. FIXED COSTS + RISK
rc = 50 # Risk cost coefficient
F_bh = { (b,h): int(cbh[(b,h)] * (1.2 if h=="small" else 1.3 if h=="medium" else 1.4)) for b,h in cbh } # Fixed cost base b size h
epsilon_bh = { (b,h):0.10 for b,h in F_bh } # Risk factor base b size h
F_fj = { (f,j): int(cfj[(f,j)] * (1.1 if j=="small" else 1.2 if j=="medium" else 1.3)) for f,j in cfj } # Fixed cost field f size j
epsilon_fj = { (f,j):0.05 for f,j in F_fj } # Risk factor field f size j
# Inventory holding costs 
ih_b = {b: 5.0 for b in B}
ih_f = {f: 6.0 for f in F}
ih_r = {r: 4.0 for r in R}

# 5. TRANSPORT COSTS, DISTANCES, RISK
# Distance matrices
distance_pb_mat = [ # P -> B (8x15)
    [151, 148, 153, 146, 155, 149, 152, 147, 154, 150, 145, 151, 153, 148, 154],
    [147, 154, 149, 152, 145, 151, 155, 148, 150, 153, 146, 154, 149, 152, 155],
    [152, 145, 150, 154, 148, 153, 147, 151, 146, 155, 149, 152, 154, 147, 151],
    [149, 153, 146, 151, 155, 147, 154, 150, 145, 152, 148, 155, 146, 153, 150],
    [155, 148, 152, 147, 151, 146, 150, 154, 149, 153, 145, 151, 150, 155, 148],
    [146, 151, 154, 149, 145, 153, 148, 155, 152, 147, 150, 146, 153, 151, 154],
    [150, 155, 147, 153, 149, 151, 145, 152, 154, 146, 151, 148, 155, 150, 147],
    [153, 146, 151, 148, 154, 150, 155, 145, 147, 152, 149, 154, 151, 148, 150],
]
distance_bf_mat = [ # B -> F (15x15)
    [ 98, 103,  96, 101, 104,  97, 100, 105,  95, 102,  99, 104,  97, 101,  96],
    [104,  97, 102,  95, 100, 105,  98, 103,  96, 101, 104,  97, 100, 105,  95],
    [ 99, 105,  98, 103,  96, 101, 104,  97, 100, 105,  95, 102,  99, 104,  97],
    [102,  95, 100, 105,  98, 103,  96, 101, 104,  97, 100, 105,  95, 102,  99],
    [ 97, 101, 104,  96, 100, 105,  95, 102,  99, 104,  97, 101, 105,  98, 103],
    [105,  98, 103,  97, 101, 104,  96, 100, 105,  95, 102,  99, 104,  97, 101],
    [ 96, 100, 105,  95, 102,  99, 104,  97, 101, 105,  98, 103,  96, 100, 104],
    [101, 104,  97, 100, 105,  95, 102,  99, 104,  97, 101, 105,  98, 103,  96],
    [ 98, 102,  95, 100, 104,  97, 101, 105,  99, 103,  96, 100, 104,  97, 102],
    [100, 105,  98, 103,  96, 100, 104,  97, 102,  95, 101, 105,  99, 103,  97],
    [103,  96, 101, 104,  97, 102,  95, 100, 105,  99, 103,  96, 101, 104,  98],
    [ 95, 101, 105,  99, 103,  96, 100, 104,  97, 102,  95, 101, 105,  98, 103],
    [104,  97, 100, 105,  98, 103,  97, 101, 104,  96, 100, 105,  95, 102,  99],
    [ 97, 103,  96, 102,  95, 100, 105,  99, 104,  98, 103,  96, 102,  95, 101],
    [102,  99, 104,  97, 101, 105,  98, 103,  96, 100, 104,  97, 102,  95, 100]
]
distance_fr_mat = [ # F -> R (15x5)
    [ 71, 68, 73, 66, 75],
    [ 67, 74, 69, 72, 65],
    [ 73, 66, 71, 74, 68],
    [ 70, 75, 67, 71, 73],
    [ 65, 72, 74, 68, 70],
    [ 74, 69, 65, 73, 71],
    [ 68, 71, 75, 67, 72],
    [ 72, 67, 70, 65, 74],
    [ 66, 73, 71, 75, 69],
    [ 75, 70, 68, 72, 66],
    [ 69, 65, 72, 70, 75],
    [ 71, 74, 66, 73, 67],
    [ 67, 70, 73, 69, 75],
    [ 73, 68, 75, 65, 71],
    [ 70, 72, 69, 74, 66],
]
distance_rd_mat = [ # R -> D (5x4)
    [121, 118, 124, 116],
    [117, 123, 119, 125],
    [124, 116, 122, 118],
    [119, 125, 117, 123],
    [122, 115, 120, 124],
]

# Convert distance matrices to dictionaries
dis_pb = {(P[i], B[j]): distance_pb_mat[i][j] for i in range(len(P)) for j in range(len(B))}
dis_bf = {(B[i], F[j]): distance_bf_mat[i][j] for i in range(len(B)) for j in range(len(F))}
dis_fr = {(F[i], R[j]): distance_fr_mat[i][j] for i in range(len(F)) for j in range(len(R))}
dis_rd = {(R[i], D[j]): distance_rd_mat[i][j] for i in range(len(R)) for j in range(len(D))}

# Transport cost per unit per distance & risk factors
tc_pb   = { (p,b): 2   for p in P for b in B }
g_pb    = { (p,b):0.03 for p in P for b in B } # Risk P->B
tc_bf   = { (b,f): 3   for b in B for f in F }
g_bf    = { (b,f):0.02 for b in B for f in F } # Risk B->F
tc_fr   = { (f,r): 4    for f in F for r in R }
g_fr    = { (f,r):0.015 for f in F for r in R } # Risk F->R
tc_rd   = { (r,d): 5    for r in R for d in D }
g_rd    = { (r,d):0.01  for r in R for d in D } # Risk R->D

# 6. BIG‐M
Z = sum(supply for (p, t), supply in A.items() if t == T[0]) # Total supply period 1
# --- [End of Problem Data] ---


# --- GLNPSO Parameters ---
N_PARTICLES = 50
MAX_ITER = 3 
W = 0.7      # Inertia weight
C_P = 1.5    # Accel. pbest
C_G = 1.5    # Accel. gbest
C_L = 1.0    # Accel. lbest
C_N = 1.0    # Accel. nbest
K_NEIGHBORS = 5 # Neighbors for lbest
V_MAX = 0.5     # Max velocity
THRESHOLD = 0.6 # Decode threshold
INFEASIBILITY_PENALTY = 1e12

# --- GLNPSO Particle Class ---
class Particle:
    def __init__(self, dim):
        self.position = np.random.rand(dim) # theta_ih
        self.velocity = np.random.uniform(-V_MAX, V_MAX, dim) # lambda_ih
        self.pbest_position = self.position.copy() # epsilon_ih^pbest
        self.pbest_fitness = float('inf')
        self.current_fitness = float('inf')
        # GLNPSO specific
        self.lbest_position = self.position.copy() # epsilon_ih^lbest
        self.lbest_fitness = float('inf')
        self.nbest_position = self.position.copy() # epsilon_ih^nbest
        self.nbest_fitness = float('inf')

# --- Fitness Evaluation Functions ---
def decode_position(position, threshold=THRESHOLD):
    """Decodes position to binary X_bh, X_fj and fixed costs."""
    X_bh_decoded = {(b, h): 0 for b in B for h in H}
    X_fj_decoded = {(f, j): 0 for f in F for j in J}
    fixed_cost = 0.0
    risk_cost_fixed = 0.0
    current_idx = 0
    base_indices = {b: [] for b in B}
    for b_idx, b in enumerate(B):
        for h_idx, h in enumerate(H):
            base_indices[b].append((current_idx + h_idx, h))
        current_idx += len(H)
    for b in B:
        best_h = None
        max_val = -1
        indices_h = base_indices[b]
        for idx, h in indices_h:
            if idx < len(position) and position[idx] > threshold and position[idx] > max_val:
                max_val = position[idx]
                best_h = h
        if best_h is not None:
            X_bh_decoded[(b, best_h)] = 1
            fixed_cost += F_bh.get((b, best_h), 0)
            risk_cost_fixed += epsilon_bh.get((b, best_h), 0) * rc
    field_start_index = len(B) * len(H)
    current_idx = field_start_index
    field_indices = {f: [] for f in F}
    for f_idx, f in enumerate(F):
         for j_idx, j in enumerate(J):
             field_indices[f].append((current_idx + j_idx, j))
         current_idx += len(J)
    for f in F:
        best_j = None
        max_val = -1
        indices_j = field_indices[f]
        for idx, j in indices_j:
             if idx < len(position) and position[idx] > threshold and position[idx] > max_val:
                 max_val = position[idx]
                 best_j = j
        if best_j is not None:
            X_fj_decoded[(f, best_j)] = 1
            fixed_cost += F_fj.get((f, best_j), 0)
            risk_cost_fixed += epsilon_fj.get((f, best_j), 0) * rc
    return X_bh_decoded, X_fj_decoded, fixed_cost, risk_cost_fixed

def solve_subproblem(X_bh_fixed, X_fj_fixed, time_limit=15):
    """Solves the LP subproblem for fixed facilities."""
    subprob = pulp.LpProblem("Flow_Subproblem", pulp.LpMinimize)
    # Variables
    Y_pb = pulp.LpVariable.dicts("Y_pb", (P,B,T),  cat="Binary") # Link used P->B
    Y_bf = pulp.LpVariable.dicts("Y_bf", (B,F,T),  cat="Binary") # Link used B->F
    Y_fr = pulp.LpVariable.dicts("Y_fr", (F,R,T),  cat="Binary") # Link used F->R
    Y_rd = pulp.LpVariable.dicts("Y_rd", (R,D,T),  cat="Binary") # Link used R->D
    U_pb = pulp.LpVariable.dicts("U_pb", (P,B,T),  lowBound=0) # Flow P->B
    U_bf = pulp.LpVariable.dicts("U_bf", (B,F,T),  lowBound=0) # Flow B->F
    U_fr = pulp.LpVariable.dicts("U_fr", (F,R,T),  lowBound=0) # Flow F->R
    U_rd = pulp.LpVariable.dicts("U_rd", (R,D,T),  lowBound=0) # Flow R->D
    IN_b = pulp.LpVariable.dicts("IN_b",(B,T),     lowBound=0) # Inventory Base b
    IN_f = pulp.LpVariable.dicts("IN_f",(F,T),     lowBound=0) # Inventory Field f
    IN_r = pulp.LpVariable.dicts("IN_r",(R,T),     lowBound=0) # Inventory Regional r
    # Objective (Variable Costs)
    sub_obj = []
    for p in P:
        for b in B:
            is_base_open_val = sum(X_bh_fixed.get((b,h), 0) for h in H)
            if is_base_open_val > 0.5:
                for t in T:
                    sub_obj.append(tc_pb[(p,b)]*dis_pb[(p,b)]*U_pb[p][b][t]) # Transport cost
                    sub_obj.append(g_pb[(p,b)]*rc*Y_pb[p][b][t])            # Transport risk
    for b in B:
        is_base_open_val = sum(X_bh_fixed.get((b,h), 0) for h in H)
        if is_base_open_val > 0.5:
            for f in F:
                 is_field_open_val = sum(X_fj_fixed.get((f,j), 0) for j in J)
                 if is_field_open_val > 0.5:
                    for t in T:
                        sub_obj.append(tc_bf[(b,f)]*dis_bf[(b,f)]*U_bf[b][f][t]) # Transport cost
                        sub_obj.append(g_bf[(b,f)]*rc*Y_bf[b][f][t])            # Transport risk
    for f in F:
         is_field_open_val = sum(X_fj_fixed.get((f,j), 0) for j in J)
         if is_field_open_val > 0.5:
            for r in R:
                for t in T:
                    sub_obj.append(tc_fr[(f,r)]*dis_fr[(f,r)]*U_fr[f][r][t]) # Transport cost
                    sub_obj.append(g_fr[(f,r)]*rc*Y_fr[f][r][t])            # Transport risk
    for r in R:
        for d in D:
            for t in T:
                sub_obj.append(tc_rd[(r,d)]*dis_rd[(r,d)]*U_rd[r][d][t]) # Transport cost
                sub_obj.append(g_rd[(r,d)]*rc*Y_rd[r][d][t])            # Transport risk
    subprob += pulp.lpSum(sub_obj), "Total_Variable_Cost"
    # Constraints
    # Supply
    for p in P:
        for t in T:
            subprob += pulp.lpSum(U_pb[p][b][t] for b in B if sum(X_bh_fixed.get((b,h), 0) for h in H) > 0.5) <= A.get((p,t), 0), f"supply_{p}_{t}"
    # Coupling & Facility Open
    for p in P:
        for b in B:
             is_base_open_val = sum(X_bh_fixed.get((b,h), 0) for h in H)
             for t in T:
                subprob += U_pb[p][b][t] <= Z * Y_pb[p][b][t], f"pb_couple_{p}_{b}_{t}"
                subprob += Y_pb[p][b][t] <= is_base_open_val, f"pb_assign_{p}_{b}_{t}"
                if is_base_open_val < 0.5: subprob += U_pb[p][b][t] == 0, f"pb_force_zero_u_{p}_{b}_{t}"
    for b in B:
        is_base_open_val = sum(X_bh_fixed.get((b,h), 0) for h in H)
        for f in F:
            is_field_open_val = sum(X_fj_fixed.get((f,j), 0) for j in J)
            for t in T:
                subprob += U_bf[b][f][t] <= Z * Y_bf[b][f][t], f"bf_couple_{b}_{f}_{t}"
                subprob += Y_bf[b][f][t] <= is_base_open_val, f"bf_from_{b}_{f}_{t}"
                subprob += Y_bf[b][f][t] <= is_field_open_val, f"bf_to_{b}_{f}_{t}"
                if is_base_open_val < 0.5 or is_field_open_val < 0.5: subprob += U_bf[b][f][t] == 0, f"bf_force_zero_u_{b}_{f}_{t}"
    for f in F:
        is_field_open_val = sum(X_fj_fixed.get((f,j), 0) for j in J)
        for r in R:
            for t in T:
                subprob += U_fr[f][r][t] <= Z * Y_fr[f][r][t], f"fr_couple_{f}_{r}_{t}"
                subprob += Y_fr[f][r][t] <= is_field_open_val, f"fr_assign_{f}_{r}_{t}"
                if is_field_open_val < 0.5: subprob += U_fr[f][r][t] == 0, f"fr_force_zero_u_{f}_{r}_{t}"
    for r in R:
        for d in D:
            for t in T: subprob += U_rd[r][d][t] <= Z * Y_rd[r][d][t], f"rd_couple_{r}_{d}_{t}"
    # Demand
    for d in D:
        for t in T: subprob += pulp.lpSum(U_rd[r][d][t] for r in R) == L.get((d,t), 0), f"demand_{d}_{t}"
    # Inventory Balance (T=1, prev_inv=0)
    for b in B:
        is_base_open_val = sum(X_bh_fixed.get((b,h), 0) for h in H)
        if is_base_open_val > 0.5:
            for t_val in T:
                prev_inv = 0
                inflow = pulp.lpSum(U_pb[p][b][t_val] for p in P)
                outflow = pulp.lpSum(U_bf[b][f][t_val] for f in F if sum(X_fj_fixed.get((f,j), 0) for j in J) > 0.5)
                subprob += prev_inv + inflow - outflow == IN_b[b][t_val], f"inv_bal_base_{b}_{t_val}"
        else:
             for t_val in T: subprob += IN_b[b][t_val] == 0, f"inv_bal_base_zero_{b}_{t_val}"
    for f in F:
        is_field_open_val = sum(X_fj_fixed.get((f,j), 0) for j in J)
        if is_field_open_val > 0.5:
            for t_val in T:
                prev_inv = 0
                inflow = pulp.lpSum(U_bf[b][f][t_val] for b in B if sum(X_bh_fixed.get((b,h), 0) for h in H) > 0.5)
                outflow = pulp.lpSum(U_fr[f][r][t_val] for r in R)
                subprob += prev_inv + inflow - outflow == IN_f[f][t_val], f"inv_bal_field_{f}_{t_val}"
        else:
            for t_val in T: subprob += IN_f[f][t_val] == 0, f"inv_bal_field_zero_{f}_{t_val}"
    for r in R:
        for t_val in T:
            prev_inv = 0
            inflow = pulp.lpSum(U_fr[f][r][t_val] for f in F if sum(X_fj_fixed.get((f,j), 0) for j in J) > 0.5)
            outflow = pulp.lpSum(U_rd[r][d][t_val] for d in D)
            subprob += prev_inv + inflow - outflow == IN_r[r][t_val], f"inv_bal_regional_{r}_{t_val}"
    # Inventory Capacity
    for b in B:
        base_capacity = sum(cbh[(b,h)] * X_bh_fixed.get((b,h), 0) for h in H)
        for t_val in T: subprob += IN_b[b][t_val] <= base_capacity, f"cap_base_inv_{b}_{t_val}"
    for f in F:
        field_capacity = sum(cfj[(f,j)] * X_fj_fixed.get((f,j), 0) for j in J)
        for t_val in T: subprob += IN_f[f][t_val] <= field_capacity, f"cap_field_inv_{f}_{t_val}"
    for r in R:
        for t_val in T: subprob += IN_r[r][t_val] <= cr[r], f"cap_regional_inv_{r}_{t_val}"
    # Flow Capacity (Throughput)
    for b in B:
        base_capacity = sum(cbh[(b,h)] * X_bh_fixed.get((b,h), 0) for h in H)
        for t_val in T: subprob += pulp.lpSum(U_pb[p][b][t_val] for p in P) <= base_capacity, f"cap_base_flow_in_{b}_{t_val}"
    for f in F:
        field_capacity = sum(cfj[(f,j)] * X_fj_fixed.get((f,j), 0) for j in J)
        for t_val in T:
            inflow = pulp.lpSum(U_bf[b][f][t_val] for b in B if sum(X_bh_fixed.get((b,h), 0) for h in H) > 0.5)
            subprob += inflow <= field_capacity, f"cap_field_flow_in_{f}_{t_val}"
    for r in R:
        for t_val in T:
            inflow = pulp.lpSum(U_fr[f][r][t_val] for f in F if sum(X_fj_fixed.get((f,j), 0) for j in J) > 0.5)
            subprob += inflow <= cr[r], f"cap_reg_flow_in_{r}_{t_val}"
    # Solve
    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)
    subprob.solve(solver)
    # Results
    solved_variables = {}
    status = subprob.status
    variable_cost = None
    if status == pulp.LpStatusOptimal:
        variable_cost = pulp.value(subprob.objective)
        solved_variables['U_pb'] = {(p, b, t): U_pb[p][b][t].varValue for p in P for b in B for t in T if U_pb[p][b][t].varValue is not None}
        solved_variables['U_bf'] = {(b, f, t): U_bf[b][f][t].varValue for b in B for f in F for t in T if U_bf[b][f][t].varValue is not None}
        solved_variables['U_fr'] = {(f, r, t): U_fr[f][r][t].varValue for f in F for r in R for t in T if U_fr[f][r][t].varValue is not None}
        solved_variables['U_rd'] = {(r, d, t): U_rd[r][d][t].varValue for r in R for d in D for t in T if U_rd[r][d][t].varValue is not None}
    else:
        variable_cost = INFEASIBILITY_PENALTY
        solved_variables = {}
    return variable_cost, status, solved_variables

def evaluate_fitness_parallel(position):
    """Evaluates fitness: decode, solve subproblem, return total cost."""
    X_bh_fixed, X_fj_fixed, fixed_cost, risk_cost_fixed = decode_position(position)
    if not any(X_bh_fixed.values()) and not any(X_fj_fixed.values()):
         return INFEASIBILITY_PENALTY
    variable_cost, status, _ = solve_subproblem(X_bh_fixed, X_fj_fixed, time_limit=15)
    if status == pulp.LpStatusOptimal:
        total_cost = fixed_cost + risk_cost_fixed + variable_cost
        return total_cost
    else:
        penalty_cost = fixed_cost + risk_cost_fixed + variable_cost
        penalty_cost = max(penalty_cost, INFEASIBILITY_PENALTY)
        return penalty_cost
# ==============================================================================

# --- GLNPSO Helper Functions ---
def find_lbest(particle_index, swarm, k):
    """Finds lbest among k topological neighbors (ring topology)."""
    num_particles = len(swarm)
    if k >= num_particles: k = num_particles - 1
    if k % 2 == 0: k -= 1
    if k < 1: k = 1
    best_neighbor_fitness = float('inf')
    best_neighbor_position = swarm[particle_index].pbest_position
    half_k = k // 2
    neighbor_indices = []
    for j in range(-half_k, half_k + 1):
         neighbor_indices.append((particle_index + j) % num_particles)
    for idx in neighbor_indices:
        neighbor = swarm[idx]
        if neighbor.pbest_fitness < best_neighbor_fitness:
            best_neighbor_fitness = neighbor.pbest_fitness
            best_neighbor_position = neighbor.pbest_position
    return best_neighbor_position, best_neighbor_fitness

def find_nbest(particle_index, swarm):
    """Finds nbest (best pbest of two distinct random neighbors)."""
    num_particles = len(swarm)
    possible_indices = list(range(num_particles))
    possible_indices.remove(particle_index)
    if len(possible_indices) < 2:
        if possible_indices:
            neighbor_idx = possible_indices[0]
            return swarm[neighbor_idx].pbest_position, swarm[neighbor_idx].pbest_fitness
        else:
            return swarm[particle_index].pbest_position, swarm[particle_index].pbest_fitness
    random_indices = random.sample(possible_indices, 2)
    neighbor1 = swarm[random_indices[0]]
    neighbor2 = swarm[random_indices[1]]
    if neighbor1.pbest_fitness < neighbor2.pbest_fitness:
        return neighbor1.pbest_position, neighbor1.pbest_fitness
    else:
        return neighbor2.pbest_position, neighbor2.pbest_fitness

# --- GLNPSO Main Function ---
def run_glnpso_parallel():
    """Runs the GLNPSO algorithm in parallel."""
    start_time = time.time()
    dim = len(B) * len(H) + len(F) * len(J)
    swarm = [Particle(dim) for _ in range(N_PARTICLES)]
    gbest_position = np.random.rand(dim)
    gbest_fitness = float('inf')
    num_workers = max(1, os.cpu_count() - 1 if os.cpu_count() > 1 else 1)
    print(f"Starting Parallel GLNPSO with {N_PARTICLES} particles, {MAX_ITER} iterations using {num_workers} workers.")
    print(f"Parameters: W={W}, C_P={C_P}, C_G={C_G}, C_L={C_L}, C_N={C_N}, K={K_NEIGHBORS}")
    print(f"Problem dimension: {dim}")
    gbest_history = []
    for iteration in range(MAX_ITER):
        iter_start_time = time.time()
        positions_to_evaluate = [p.position for p in swarm]
        try:
            with multiprocessing.Pool(processes=num_workers) as pool:
                fitness_results = pool.map(evaluate_fitness_parallel, positions_to_evaluate)
        except Exception as e:
            print(f"\nError during parallel fitness evaluation in iteration {iteration+1}: {e}")
            raise e
        evals_this_iter = len(fitness_results)
        new_gbest_found_this_iter = False
        for i, particle in enumerate(swarm):
            fitness = fitness_results[i]
            particle.current_fitness = fitness
            if fitness < particle.pbest_fitness:
                particle.pbest_fitness = fitness
                particle.pbest_position = particle.position.copy()
                if fitness < gbest_fitness:
                    gbest_fitness = fitness
                    gbest_position = particle.position.copy()
                    new_gbest_found_this_iter = True
        for i, particle in enumerate(swarm):
            lbest_pos, lbest_fit = find_lbest(i, swarm, K_NEIGHBORS)
            particle.lbest_position = lbest_pos
            particle.lbest_fitness = lbest_fit
            nbest_pos, nbest_fit = find_nbest(i, swarm)
            particle.nbest_position = nbest_pos
            particle.nbest_fitness = nbest_fit
        gbest_history.append(gbest_fitness)
        for particle in swarm:
            r1 = np.random.rand(dim)
            r2 = np.random.rand(dim)
            r3 = np.random.rand(dim)
            r4 = np.random.rand(dim)
            # Eq. (44)
            inertia_term = W * particle.velocity
            cognitive_term = C_P * r1 * (particle.pbest_position - particle.position)
            social_term = C_G * r2 * (gbest_position - particle.position)
            local_term = C_L * r3 * (particle.lbest_position - particle.position)
            neighbor_term = C_N * r4 * (particle.nbest_position - particle.position)
            particle.velocity = inertia_term + cognitive_term + social_term + local_term + neighbor_term
            particle.velocity = np.clip(particle.velocity, -V_MAX, V_MAX)
            # Eq. (45)
            particle.position += particle.velocity
            particle.position = np.clip(particle.position, 0, 1)
        iter_time = time.time() - iter_start_time
        gbest_status = "(New Best!)" if new_gbest_found_this_iter else ""
        print(f"Iteration {iteration+1}/{MAX_ITER} completed in {iter_time:.2f}s. Evals: {evals_this_iter}. "
              f"Current Best Fitness: {gbest_fitness:.2f} {gbest_status}")
    total_time = time.time() - start_time
    print(f"\nGLNPSO finished in {total_time:.2f} seconds.")
    print(f"Best fitness found during GLNPSO run: {gbest_fitness:.2f}")
    if gbest_fitness >= INFEASIBILITY_PENALTY:
        print("\nWarning: Best solution found likely corresponds to an infeasible configuration.")
        return None, None, None, gbest_history
    best_X_bh, best_X_fj, _, _ = decode_position(gbest_position, threshold=THRESHOLD)
    return (best_X_bh, best_X_fj), gbest_fitness, gbest_position, gbest_history

# --- Main Execution Block ---
if __name__ == "__main__":
    run_results = run_glnpso_parallel()
    if run_results is None or run_results[0] is None:
         print("\nGLNPSO failed to find a potentially feasible solution or encountered an error.")
         best_X_config, best_fitness_pso, best_position, gbest_history = None, None, None, None
         exit()
    else:
        (best_X_bh, best_X_fj), best_fitness_pso, best_position, gbest_history = run_results
        best_X_config = (best_X_bh, best_X_fj)
    final_total_cost = None
    final_status = None
    final_solved_vars = None
    if best_X_config is not None:
        print("\n=== Re-solving Subproblem for Best GLNPSO Configuration ===")
        final_variable_cost, final_status, final_solved_vars = solve_subproblem(
            best_X_config[0], best_X_config[1], time_limit=60 # Longer time limit for final solve
        )
        if final_status == pulp.LpStatusOptimal:
            print(f"Final Subproblem Status: {pulp.LpStatus[final_status]}")
            final_fixed_cost_recalc = 0.0
            final_risk_cost_fixed_recalc = 0.0
            for (b,h), val in best_X_config[0].items():
                if val > 0.5:
                    final_fixed_cost_recalc += F_bh.get((b, h), 0)
                    final_risk_cost_fixed_recalc += epsilon_bh.get((b, h), 0) * rc
            for (f,j), val in best_X_config[1].items():
                 if val > 0.5:
                    final_fixed_cost_recalc += F_fj.get((f, j), 0)
                    final_risk_cost_fixed_recalc += epsilon_fj.get((f, j), 0) * rc
            final_total_cost = final_fixed_cost_recalc + final_risk_cost_fixed_recalc + final_variable_cost
            print(f"Final Calculated Total Cost: {final_total_cost:.2f}")
            print(f"  Breakdown: Fixed={final_fixed_cost_recalc:.2f}, Risk_Fixed={final_risk_cost_fixed_recalc:.2f}, Variable={final_variable_cost:.2f}")
            print(f"(GLNPSO Best Fitness during run was: {best_fitness_pso:.2f})")
        else:
            print("\n=== FINAL SUBPROBLEM FAILED TO SOLVE OPTIMALLY ===")
            print(f"Status: {pulp.LpStatus[final_status]}")
            final_solved_vars = None
    if final_solved_vars is not None and final_status == pulp.LpStatusOptimal:
        print("\n=== FINAL SOLUTION OUTPUT (from re-solve) ===")
        best_X_bh_final = best_X_config[0]
        best_X_fj_final = best_X_config[1]
        print("\n=== ACTIVATED FACILITIES (from GLNPSO gbest) ===")
        opened_base = sorted([(b, h) for (b, h), val in best_X_bh_final.items() if val > 0.5])
        used_base = sorted({b for b, h in opened_base})
        print("Base silos opened:", opened_base if opened_base else "None")
        opened_field = sorted([(f, j) for (f, j), val in best_X_fj_final.items() if val > 0.5])
        used_field = sorted({f for f, j in opened_field})
        print("Field silos opened:", opened_field if opened_field else "None")
        print("\n>> Flows (U) for Final Solution (Period T=1):")
        U_pb_vals = final_solved_vars.get('U_pb', {})
        U_bf_vals = final_solved_vars.get('U_bf', {})
        U_fr_vals = final_solved_vars.get('U_fr', {})
        U_rd_vals = final_solved_vars.get('U_rd', {})
        t_rep = T[0]
        print(f"\n--- Period {t_rep} ---")
        used_proc_t = set(); print(f"    --- P->B Flows (Period {t_rep}) ---"); flows_found_pb = False
        for p in P:
            for b in B:
                if sum(best_X_bh_final.get((b,h), 0) for h in H) > 0.5:
                     flow = U_pb_vals.get((p, b, t_rep), 0.0)
                     if flow > 1e-6: print(f"        U_pb[{p}->{b}] = {flow:.1f}"); used_proc_t.add(p); flows_found_pb = True
        if not flows_found_pb: print("        None")
        print(f"\n    --- B->F Flows (Period {t_rep}) ---"); flows_found_bf = False
        for b in B:
             if sum(best_X_bh_final.get((b,h), 0) for h in H) > 0.5:
                for f in F:
                     if sum(best_X_fj_final.get((f,j), 0) for j in J) > 0.5:
                        flow = U_bf_vals.get((b, f, t_rep), 0.0)
                        if flow > 1e-6: print(f"        U_bf[{b}->{f}] = {flow:.1f}"); flows_found_bf = True
        if not flows_found_bf: print("        None")
        used_reg_t = set(); print(f"\n    --- F->R Flows (Period {t_rep}) ---"); flows_found_fr = False
        for f in F:
            if sum(best_X_fj_final.get((f,j), 0) for j in J) > 0.5:
                for r in R:
                    flow = U_fr_vals.get((f, r, t_rep), 0.0)
                    if flow > 1e-6: print(f"        U_fr[{f}->{r}] = {flow:.1f}"); used_reg_t.add(r); flows_found_fr = True
        if not flows_found_fr: print("        None")
        used_dest_t = set(); print(f"\n    --- R->D Flows (Period {t_rep}) ---"); flows_found_rd = False
        for r in R:
            for d in D:
                flow = U_rd_vals.get((r, d, t_rep), 0.0)
                if flow > 1e-6: print(f"        U_rd[{r}->{d}] = {flow:.1f}"); used_dest_t.add(d); flows_found_rd = True
        if not flows_found_rd: print("        None")
        print(f"\n    Summary for Period {t_rep}:")
        print(f"    Procurement centers used: {sorted(list(used_proc_t)) if used_proc_t else 'None'}")
        print(f"    Base silos used: {used_base if used_base else 'None'}")
        print(f"    Field silos used: {used_field if used_field else 'None'}")
        print(f"    Regional warehouses used (receiving flow): {sorted(list(used_reg_t)) if used_reg_t else 'None'}")
        print(f"    Destination warehouses used (receiving flow): {sorted(list(used_dest_t)) if used_dest_t else 'None'}")
        # Visualization
        t0 = T[0]
        print(f"\nGenerating network graph for Period {t0}...")
        G = nx.DiGraph()
        node_types = {}
        for p_node in P: node_types[p_node] = 'Procurement'
        for b_node in B: node_types[b_node] = 'Base'
        for f_node in F: node_types[f_node] = 'Field'
        for r_node in R: node_types[r_node] = 'Regional'
        for d_node in D: node_types[d_node] = 'Destination'
        all_nodes = P + B + F + R + D
        for node in all_nodes:
            if node in node_types: G.add_node(node, node_type=node_types[node])
        active_nodes_t0 = set(); max_flow_t0 = 1.0
        for p in P:
            for b in used_base:
                 flow = U_pb_vals.get((p, b, t0), 0.0)
                 if flow > 1e-6: G.add_edge(p, b, weight=flow); active_nodes_t0.add(p); active_nodes_t0.add(b); max_flow_t0 = max(max_flow_t0, flow)
        for b in used_base:
            for f in used_field:
                flow = U_bf_vals.get((b, f, t0), 0.0)
                if flow > 1e-6: G.add_edge(b, f, weight=flow); active_nodes_t0.add(b); active_nodes_t0.add(f); max_flow_t0 = max(max_flow_t0, flow)
        for f in used_field:
            for r in R:
                flow = U_fr_vals.get((f, r, t0), 0.0)
                if flow > 1e-6: G.add_edge(f, r, weight=flow); active_nodes_t0.add(f); active_nodes_t0.add(r); max_flow_t0 = max(max_flow_t0, flow)
        for r in R:
            for d in D:
                flow = U_rd_vals.get((r, d, t0), 0.0)
                if flow > 1e-6: G.add_edge(r, d, weight=flow); active_nodes_t0.add(r); active_nodes_t0.add(d); max_flow_t0 = max(max_flow_t0, flow)
        color_map = {'Procurement': 'skyblue', 'Base': 'lightgreen', 'Field': 'orange', 'Regional': 'violet', 'Destination': 'salmon', 'Unknown': 'grey'}
        node_colors = [color_map.get(G.nodes[n]['node_type'], 'gray') for n in G.nodes()]
        edge_widths = [G[u][v]['weight'] / max(1.0, max_flow_t0) * 6 for u, v in G.edges()]
        pos = {}; layers = {'Procurement': 0, 'Base': 1, 'Field': 2, 'Regional': 3, 'Destination': 4}
        node_order = {'Procurement': sorted(P), 'Base': sorted(B), 'Field': sorted(F), 'Regional': sorted(R), 'Destination': sorted(D)}
        max_nodes_in_layer = 0
        if node_order: max_nodes_in_layer = max(len(nodes) for nodes in node_order.values() if nodes)
        for ntype, nodes in node_order.items():
            layer_x = layers[ntype]; num_nodes = len(nodes)
            if num_nodes == 0: continue
            total_span = max(1.0, float(max_nodes_in_layer)); v_spacing = total_span / num_nodes if num_nodes > 1 else 0
            start_y = - (v_spacing * (num_nodes - 1)) / 2.0
            for i, node in enumerate(nodes):
                 node_y = start_y + i * v_spacing
                 if node in G: pos[node] = (layer_x, node_y)
        if not G.nodes(): print("Graph has no nodes defined. Cannot visualize.")
        elif not pos: print("Node positions could not be calculated. Cannot visualize.")
        else:
            plt.figure(figsize=(18, 12))
            nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=800)
            nx.draw_networkx_edges(G, pos, width=edge_widths, arrowsize=15, edge_color='darkgrey')
            nx.draw_networkx_labels(G, pos, font_size=9, font_weight='bold')
            patches = [mpatches.Patch(color=col, label=typ) for typ, col in color_map.items() if typ != 'Unknown']
            plt.legend(handles=patches, loc='upper left', fontsize='medium', title="Node Types")
            title_str = f"Final GLNPSO Solution: Network Flow (Period {t0}) - Total Cost: {final_total_cost:.2f}"
            plt.title(title_str, fontsize=16)
            plt.axis('off'); plt.tight_layout(); plt.show()
            if gbest_history: # Plot convergence
                plt.figure(figsize=(10, 6))
                plt.plot(range(1, len(gbest_history) + 1), gbest_history, marker='o', linestyle='-')
                plt.xlabel("Iteration"); plt.ylabel("Best Fitness (gbest)"); plt.title("GLNPSO Convergence")
                plt.grid(True); current_values = plt.gca().get_yticks()
                plt.gca().set_yticklabels(['{:,.2f}'.format(x) for x in current_values])
                plt.tight_layout(); plt.show()
    elif best_X_config is not None:
         print("\nCould not generate final report/visualization because the subproblem for the best configuration failed.")
         best_X_bh_final = best_X_config[0]; best_X_fj_final = best_X_config[1]
         opened_base = sorted([(b, h) for (b, h), val in best_X_bh_final.items() if val > 0.5])
         opened_field = sorted([(f, j) for (f, j), val in best_X_fj_final.items() if val > 0.5])
         print("\n--- Configuration found by GLNPSO (Subproblem Failed) ---")
         print("Base silos intended to open:", opened_base if opened_base else "None")
         print("Field silos intended to open:", opened_field if opened_field else "None")
    else:
        print("\nGLNPSO did not find a potentially feasible configuration. No results to report or visualize.")
    print("\nExecution finished.")