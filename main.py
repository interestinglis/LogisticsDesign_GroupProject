import pulp
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

demandsen = 800
# ---------------------------------
# 1. INDEX SETS (fixed)
# ---------------------------------
P = [f"P{i}" for i in range(1,9)]       # P1–P8
B = [f"B{i}" for i in range(1,16)]      # B1–B15
F = [f"F{i}" for i in range(1,16)]      # F1–F15
R = [f"R{i}" for i in range(1,6)]       # R1–R5
D = [f"D{i}" for i in range(1,5)]       # D1–D4
T = [1,2,3]                           # three time periods
H = ["small", "medium", "large"]       # base‐silo sizes
J = ["small", "medium", "large"]       # field‐silo sizes

# ---------------------------------
# 2. DEMAND & SUPPLY 
# ---------------------------------
#Supply each time preriod
A = {
    ("P1",1):800, ("P1",2):650, ("P1",3):620,
    ("P2",1):750, ("P2",2):730, ("P2",3):710,
    ("P3",1):700, ("P3",2):780, ("P3",3):820,
    ("P4",1):950, ("P4",2):590, ("P4",3):610,
    ("P5",1):870, ("P5",2):690, ("P5",3):710,
    ("P6",1):820, ("P6",2):840, ("P6",3):860,
    ("P7",1):750, ("P7",2):770, ("P7",3):790,
    ("P8",1):700, ("P8",2):920, ("P8",3):880,
}
#Demand each time period
L = {
    ("D1",1):demandsen, ("D1",2):demandsen, ("D1",3):demandsen,
    ("D2",1):demandsen, ("D2",2):demandsen, ("D2",3):demandsen,
    ("D3",1):demandsen, ("D3",2):demandsen, ("D3",3):demandsen,
    ("D4",1):demandsen, ("D4",2):demandsen, ("D4",3):demandsen,
}
    # ---------------------------------
    # 3. STORAGE CAPACITY PARAMETERS
    # --------------------------------

cbh = { (b,h): (1000 if h=="small" else 1500 if h=="medium" else 2000)
            for b in B for h in H }

cfj = { (f,j): ( 2000 if j=="small" else 2500 if j=="medium" else 3800)
            for f in F for j in J }

cr  = { r: 1500 for r in R }

# ---------------------------------
# 4. FIXED COSTS + RISK
# ---------------------------------
rc = 50

F_bh = {
    (b,h): int(cbh[(b,h)] * (1.2 if h=="small"
                          else 1.3 if h=="medium"
                          else 1.4))
    for b,h in cbh
}
epsilon_bh = { (b,h):0.10 for b,h in F_bh }

F_fj = {
    (f,j): int(cfj[(f,j)] * (1.1 if j=="small"
                          else 1.2 if j=="medium"
                          else 1.3))
    for f,j in cfj
}
epsilon_fj = { (f,j):0.05 for f,j in F_fj }

ih_b = {b: 5.0 for b in B}
ih_f = {f: 6.0 for f in F}
ih_r = {r: 4.0 for r in R}


# ---------------------------------
# 5. TRANSPORT COSTS, DISTANCES, RISK
# ---------------------------------

#Dist matrix
distance_pb_mat = [
    [151, 148, 153, 146, 155, 149, 152, 147, 154, 150, 145, 151, 153, 148, 154],  # P1
    [147, 154, 149, 152, 145, 151, 155, 148, 150, 153, 146, 154, 149, 152, 155],  # P2
    [152, 145, 150, 154, 148, 153, 147, 151, 146, 155, 149, 152, 154, 147, 151],  # P3
    [149, 153, 146, 151, 155, 147, 154, 150, 145, 152, 148, 155, 146, 153, 150],  # P4
    [155, 148, 152, 147, 151, 146, 150, 154, 149, 153, 145, 151, 150, 155, 148],  # P5
    [146, 151, 154, 149, 145, 153, 148, 155, 152, 147, 150, 146, 153, 151, 154],  # P6
    [150, 155, 147, 153, 149, 151, 145, 152, 154, 146, 151, 148, 155, 150, 147],  # P7
    [153, 146, 151, 148, 154, 150, 155, 145, 147, 152, 149, 154, 151, 148, 150],  # P8
]

# 2b) Base → Field (15×15) - Base ~100, Range ~95-105
distance_bf_mat = [
    [ 98, 103,  96, 101, 104,  97, 100, 105,  95, 102,  99, 104,  97, 101,  96],  # B1
    [104,  97, 102,  95, 100, 105,  98, 103,  96, 101, 104,  97, 100, 105,  95],  # B2
    [ 99, 105,  98, 103,  96, 101, 104,  97, 100, 105,  95, 102,  99, 104,  97],  # B3
    [102,  95, 100, 105,  98, 103,  96, 101, 104,  97, 100, 105,  95, 102,  99],  # B4
    [ 97, 101, 104,  96, 100, 105,  95, 102,  99, 104,  97, 101, 105,  98, 103],  # B5
    [105,  98, 103,  97, 101, 104,  96, 100, 105,  95, 102,  99, 104,  97, 101],  # B6
    [ 96, 100, 105,  95, 102,  99, 104,  97, 101, 105,  98, 103,  96, 100, 104],  # B7
    [101, 104,  97, 100, 105,  95, 102,  99, 104,  97, 101, 105,  98, 103,  96],  # B8
    [ 98, 102,  95, 100, 104,  97, 101, 105,  99, 103,  96, 100, 104,  97, 102],  # B9
    [100, 105,  98, 103,  96, 100, 104,  97, 102,  95, 101, 105,  99, 103,  97],  # B10
    [103,  96, 101, 104,  97, 102,  95, 100, 105,  99, 103,  96, 101, 104,  98],  # B11
    [ 95, 101, 105,  99, 103,  96, 100, 104,  97, 102,  95, 101, 105,  98, 103],  # B12
    [104,  97, 100, 105,  98, 103,  97, 101, 104,  96, 100, 105,  95, 102,  99],  # B13
    [ 97, 103,  96, 102,  95, 100, 105,  99, 104,  98, 103,  96, 102,  95, 101],  # B14
    [102,  99, 104,  97, 101, 105,  98, 103,  96, 100, 104,  97, 102,  95, 100]   # B15
]

# 2c) Field → Regional (15×5) - Base ~70, Range ~65-75
distance_fr_mat = [
    [ 71, 68, 73, 66, 75],  # F1
    [ 67, 74, 69, 72, 65],  # F2
    [ 73, 66, 71, 74, 68],  # F3
    [ 70, 75, 67, 71, 73],  # F4
    [ 65, 72, 74, 68, 70],  # F5
    [ 74, 69, 65, 73, 71],  # F6
    [ 68, 71, 75, 67, 72],  # F7
    [ 72, 67, 70, 65, 74],  # F8
    [ 66, 73, 71, 75, 69],  # F9
    [ 75, 70, 68, 72, 66],  # F10
    [ 69, 65, 72, 70, 75],  # F11
    [ 71, 74, 66, 73, 67],  # F12
    [ 67, 70, 73, 69, 75],  # F13
    [ 73, 68, 75, 65, 71],  # F14
    [ 70, 72, 69, 74, 66],  # F15
]

# 2d) Regional → Destination (5×4) - Base ~120, Range ~115-125
distance_rd_mat = [
    [121, 118, 124, 116],  # R1
    [117, 123, 119, 125],  # R2
    [124, 116, 122, 118],  # R3
    [119, 125, 117, 123],  # R4
    [122, 115, 120, 124],  # R5
]


# 3) Flatten into your dis_* dicts:
dis_pb = {
    (P[i], B[j]): distance_pb_mat[i][j]
    for i in range(len(P)) for j in range(len(B))
}
dis_bf = {
    (B[i], F[j]): distance_bf_mat[i][j]
    for i in range(len(B)) for j in range(len(F))
}
dis_fr = {
    (F[i], R[j]): distance_fr_mat[i][j]
    for i in range(len(F)) for j in range(len(R))
}
dis_rd = {
    (R[i], D[j]): distance_rd_mat[i][j]
    for i in range(len(R)) for j in range(len(D))
}

#Costs
tc_pb   = { (p,b): 2   for p in P for b in B }
g_pb    = { (p,b):0.03 for p in P for b in B }

tc_bf   = { (b,f): 3   for b in B for f in F }
g_bf    = { (b,f):0.02 for b in B for f in F }

tc_fr   = { (f,r): 4    for f in F for r in R }
g_fr    = { (f,r):0.015 for f in F for r in R }

tc_rd   = { (r,d): 5    for r in R for d in D }
g_rd    = { (r,d):0.01  for r in R for d in D }

# ---------------------------------
# 6. BIG‐M
# ---------------------------------
Z = sum(A.values())


# 9) Define decision variables…
prob = pulp.LpProblem("InvBased_Network", pulp.LpMinimize)
X_bh = pulp.LpVariable.dicts("X_bh", (B,H),    cat="Binary")
X_fj = pulp.LpVariable.dicts("X_fj", (F,J),    cat="Binary")
Y_pb = pulp.LpVariable.dicts("Y_pb", (P,B,T),  cat="Binary")
Y_bf = pulp.LpVariable.dicts("Y_bf", (B,F,T),  cat="Binary")
Y_fr = pulp.LpVariable.dicts("Y_fr", (F,R,T),  cat="Binary")
Y_rd = pulp.LpVariable.dicts("Y_rd", (R,D,T),  cat="Binary")
U_pb = pulp.LpVariable.dicts("U_pb", (P,B,T),  lowBound=0)
U_bf = pulp.LpVariable.dicts("U_bf", (B,F,T),  lowBound=0)
U_fr = pulp.LpVariable.dicts("U_fr", (F,R,T),  lowBound=0)
U_rd = pulp.LpVariable.dicts("U_rd", (R,D,T),  lowBound=0)
IN_b = pulp.LpVariable.dicts("IN_b",(B,T),     lowBound=0)
IN_f = pulp.LpVariable.dicts("IN_f",(F,T),     lowBound=0)
IN_r = pulp.LpVariable.dicts("IN_r",(R,T),     lowBound=0)


# ---------------------------------
# 4. OBJECTIVE (1.1–1.5)
# ---------------------------------
obj = []


# (1.1) facility fixed + risk
for b in B:
    for h in H:
        obj.append((F_bh[(b,h)] + epsilon_bh[(b,h)]*rc) * X_bh[b][h])
for f in F:
    for j in J:
        obj.append((F_fj[(f,j)] + epsilon_fj[(f,j)]*rc) * X_fj[f][j])

# (1.2) Procurement→Base
for p in P:
    for b in B:
        for t in T:
            obj.append(tc_pb[(p,b)]*dis_pb[(p,b)]*U_pb[p][b][t])
            obj.append(g_pb[(p,b)]*rc*Y_pb[p][b][t])

# (1.3) Base→Field
for b in B:
    for f in F:
        for t in T:
            obj.append(tc_bf[(b,f)]*dis_bf[(b,f)]*U_bf[b][f][t])
            obj.append(g_bf[(b,f)]*rc*Y_bf[b][f][t])

# (1.4) Field→Regional
for f in F:
    for r in R:
        for t in T:
            obj.append(tc_fr[(f,r)]*dis_fr[(f,r)]*U_fr[f][r][t])
            obj.append(g_fr[(f,r)]*rc*Y_fr[f][r][t])

# (1.5) Regional→Dest
for r in R:
    for d in D:
        for t in T:
            obj.append(tc_rd[(r,d)]*dis_rd[(r,d)]*U_rd[r][d][t])
            obj.append(g_rd[(r,d)]*rc*Y_rd[r][d][t])

prob += pulp.lpSum(obj), "Total_Cost_1_to_5"

# ---------------------------------
# 5. CONSTRAINTS
# ---------------------------------

# 2) supply at procurement
for p in P:
    for t in T:
        prob += (
            pulp.lpSum(U_pb[p][b][t] for b in B)
            <= A[(p,t)],
            f"supply_{p}_{t}"
        )

# 3+4+5) Procurement→Base link + assignment
for p in P:
    for b in B:
        for t in T:
            prob += (U_pb[p][b][t] <= Z*Y_pb[p][b][t],
                     f"pb_couple_{p}_{b}_{t}")
            prob += (Y_pb[p][b][t] <= pulp.lpSum(X_bh[b][h] for h in H),
                     f"pb_assign_{p}_{b}_{t}")



# 6 ) Base→Field link 
for b in B:
    for f in F:
        for t in T:
            prob += (U_bf[b][f][t] <= Z*Y_bf[b][f][t],
                     f"bf_couple_{b}_{f}_{t}")
            prob += (Y_bf[b][f][t] <= pulp.lpSum(X_bh[b][h] for h in H),
                     f"bf_from_{b}_{f}_{t}")
            prob += (Y_bf[b][f][t] <= pulp.lpSum(X_fj[f][j] for j in J),
                     f"bf_to_{b}_{f}_{t}")

# 11+12) Field→Regional
for f in F:
    for r in R:
        for t in T:
            prob += (U_fr[f][r][t] <= Z*Y_fr[f][r][t],
                     f"fr_couple_{f}_{r}_{t}")
            prob += (Y_fr[f][r][t] <= pulp.lpSum(X_fj[f][j] for j in J),
                     f"fr_assign_{f}_{r}_{t}")

# 14) Regional→Destination
for r in R:
    for d in D:
        for t in T:
            prob += (U_rd[r][d][t] <= Z*Y_rd[r][d][t],
                     f"rd_couple_{r}_{d}_{t}")

#-----------------------------------------------------            
# 15) demand satisfaction
for d in D:
    for t in T:
        prob += (
            pulp.lpSum(U_rd[r][d][t] for r in R)
            == L[(d,t)],
            f"demand_{d}_{t}"
        )

# --- (16) Base inventory‐balance ---

for b in B:
    for idx, t in enumerate(T):
        prev = 0 if idx == 0 else IN_b[b][T[idx-1]]
        prob += (
            prev
            + pulp.lpSum(U_pb[p][b][t] for p in P)
            - pulp.lpSum(U_bf[b][f][t] for f in F)
            == IN_b[b][t],
            f"inv_bal_base_{b}_{t}"
        )

# --- (17) Field inventory‐balance ---
for f in F:
    for idx, t in enumerate(T):
        prev = 0 if idx == 0 else IN_f[f][T[idx-1]]
        prob += (
            prev
            + pulp.lpSum(U_bf[b][f][t] for b in B)
            - pulp.lpSum(U_fr[f][r][t] for r in R)
            == IN_f[f][t],
            f"inv_bal_field_{f}_{t}"
        )

# --- (18) Regional inventory‐balance ---
for r in R:
    for idx, t in enumerate(T):
        prev = 0 if idx == 0 else IN_r[r][T[idx-1]]
        prob += (
            prev
            + pulp.lpSum(U_fr[f][r][t] for f in F)
            - pulp.lpSum(U_rd[r][d][t] for d in D)
            == IN_r[r][t],
            f"inv_bal_regional_{r}_{t}"
        )

# --- (19) Base‐silo capacity ---
for b in B:
    for t in T:
        prob += (
            IN_b[b][t]
            <= pulp.lpSum(cbh[(b,h)] * X_bh[b][h] for h in H),
            f"cap_base_{b}_{t}"
        )

# --- (20) Field‐silo capacity ---
for f in F:
    for t in T:
        prob += (
            IN_f[f][t]
            <= pulp.lpSum(cfj[(f,j)] * X_fj[f][j] for j in J),
            f"cap_field_{f}_{t}"
        )

# --- (21) Regional‐warehouse capacity ---
for r in R:
    for t in T:
        prob += (
            IN_r[r][t] <= cr[r],
            f"cap_regional_{r}_{t}"
        )

# 22–23) at most one silo per site
for b in B:
    prob += (pulp.lpSum(X_bh[b][h] for h in H) <= 1,
             f"one_base_{b}")
for f in F:
    prob += (pulp.lpSum(X_fj[f][j] for j in J) <= 1,
             f"one_field_{f}")

###INVENTORY BALANCE CONSTRAINTS
# 5') Base‐silo capacity on flow
for b in B:
    for t in T:
        prob += (
            pulp.lpSum(U_pb[p][b][t] for p in P)
            <= pulp.lpSum(cbh[(b,h)] * X_bh[b][h] for h in H),
            f"cap_base_flow_{b}_{t}"
        )
# 10') Field‐silo capacity on flow
for f in F:
    for t in T:
        prob += (
            pulp.lpSum(U_bf[b][f][t] for b in B)
            <= pulp.lpSum(cfj[(f,j)] * X_fj[f][j] for j in J),
            f"cap_field_flow_{f}_{t}"
        )
# 13') Regional‐warehouse capacity on flow
for r in R:
    for t in T:
        prob += (
            pulp.lpSum(U_fr[f][r][t] for f in F)
            <= cr[r],
            f"cap_reg_flow_{r}_{t}"
        )

# ---------------------------------
# 6. SOLVE & REPORT
# ---------------------------------
#time limit
solver = pulp.PULP_CBC_CMD(timeLimit=30, msg=True)

# Sensitivity analysis on field silo capacities
# Define base capacities and number of iterations
small_base = 1000
medium_base = 1500
large_base = 2800
iterations = 21  # This will go from base values to base+2000 in steps of 100

results = []

for i in range(iterations):
    # Calculate current capacities
    small_cap = small_base + (i * 100)
    medium_cap = medium_base + (i * 100)
    large_cap = large_base + (i * 100)
    
    # Update field silo capacity dictionary
    cfj = { (f,j): (small_cap if j=="small" 
                    else medium_cap if j=="medium" 
                    else large_cap)
            for f in F for j in J }

    # ---------------------------------
    # 4. FIXED COSTS + RISK
    # ---------------------------------
    rc = 50

    F_bh = {
        (b,h): int(cbh[(b,h)] * (1.2 if h=="small"
                              else 1.3 if h=="medium"
                              else 1.4))
        for b,h in cbh
    }
    epsilon_bh = { (b,h):0.10 for b,h in F_bh }

    F_fj = {
        (f,j): int(cfj[(f,j)] * (1.1 if j=="small"
                              else 1.2 if j=="medium"
                              else 1.3))
        for f,j in cfj
    }
    epsilon_fj = { (f,j):0.05 for f,j in F_fj }

    ih_b = {b: 5.0 for b in B}
    ih_f = {f: 6.0 for f in F}
    ih_r = {r: 4.0 for r in R}


    # ---------------------------------
    # 5. TRANSPORT COSTS, DISTANCES, RISK
    # ---------------------------------

    #Dist matrix
    distance_pb_mat = [
        [151, 148, 153, 146, 155, 149, 152, 147, 154, 150, 145, 151, 153, 148, 154],  # P1
        [147, 154, 149, 152, 145, 151, 155, 148, 150, 153, 146, 154, 149, 152, 155],  # P2
        [152, 145, 150, 154, 148, 153, 147, 151, 146, 155, 149, 152, 154, 147, 151],  # P3
        [149, 153, 146, 151, 155, 147, 154, 150, 145, 152, 148, 155, 146, 153, 150],  # P4
        [155, 148, 152, 147, 151, 146, 150, 154, 149, 153, 145, 151, 150, 155, 148],  # P5
        [146, 151, 154, 149, 145, 153, 148, 155, 152, 147, 150, 146, 153, 151, 154],  # P6
        [150, 155, 147, 153, 149, 151, 145, 152, 154, 146, 151, 148, 155, 150, 147],  # P7
        [153, 146, 151, 148, 154, 150, 155, 145, 147, 152, 149, 154, 151, 148, 150],  # P8
    ]

    # 2b) Base → Field (15×15) - Base ~100, Range ~95-105
    distance_bf_mat = [
        [ 98, 103,  96, 101, 104,  97, 100, 105,  95, 102,  99, 104,  97, 101,  96],  # B1
        [104,  97, 102,  95, 100, 105,  98, 103,  96, 101, 104,  97, 100, 105,  95],  # B2
        [ 99, 105,  98, 103,  96, 101, 104,  97, 100, 105,  95, 102,  99, 104,  97],  # B3
        [102,  95, 100, 105,  98, 103,  96, 101, 104,  97, 100, 105,  95, 102,  99],  # B4
        [ 97, 101, 104,  96, 100, 105,  95, 102,  99, 104,  97, 101, 105,  98, 103],  # B5
        [105,  98, 103,  97, 101, 104,  96, 100, 105,  95, 102,  99, 104,  97, 101],  # B6
        [ 96, 100, 105,  95, 102,  99, 104,  97, 101, 105,  98, 103,  96, 100, 104],  # B7
        [101, 104,  97, 100, 105,  95, 102,  99, 104,  97, 101, 105,  98, 103,  96],  # B8
        [ 98, 102,  95, 100, 104,  97, 101, 105,  99, 103,  96, 100, 104,  97, 102],  # B9
        [100, 105,  98, 103,  96, 100, 104,  97, 102,  95, 101, 105,  99, 103,  97],  # B10
        [103,  96, 101, 104,  97, 102,  95, 100, 105,  99, 103,  96, 101, 104,  98],  # B11
        [ 95, 101, 105,  99, 103,  96, 100, 104,  97, 102,  95, 101, 105,  98, 103],  # B12
        [104,  97, 100, 105,  98, 103,  97, 101, 104,  96, 100, 105,  95, 102,  99],  # B13
        [ 97, 103,  96, 102,  95, 100, 105,  99, 104,  98, 103,  96, 102,  95, 101],  # B14
        [102,  99, 104,  97, 101, 105,  98, 103,  96, 100, 104,  97, 102,  95, 100]   # B15
    ]

    # 2c) Field → Regional (15×5) - Base ~70, Range ~65-75
    distance_fr_mat = [
        [ 71, 68, 73, 66, 75],  # F1
        [ 67, 74, 69, 72, 65],  # F2
        [ 73, 66, 71, 74, 68],  # F3
        [ 70, 75, 67, 71, 73],  # F4
        [ 65, 72, 74, 68, 70],  # F5
        [ 74, 69, 65, 73, 71],  # F6
        [ 68, 71, 75, 67, 72],  # F7
        [ 72, 67, 70, 65, 74],  # F8
        [ 66, 73, 71, 75, 69],  # F9
        [ 75, 70, 68, 72, 66],  # F10
        [ 69, 65, 72, 70, 75],  # F11
        [ 71, 74, 66, 73, 67],  # F12
        [ 67, 70, 73, 69, 75],  # F13
        [ 73, 68, 75, 65, 71],  # F14
        [ 70, 72, 69, 74, 66],  # F15
    ]

    # 2d) Regional → Destination (5×4) - Base ~120, Range ~115-125
    distance_rd_mat = [
        [121, 118, 124, 116],  # R1
        [117, 123, 119, 125],  # R2
        [124, 116, 122, 118],  # R3
        [119, 125, 117, 123],  # R4
        [122, 115, 120, 124],  # R5
    ]


    # 3) Flatten into your dis_* dicts:
    dis_pb = {
        (P[i], B[j]): distance_pb_mat[i][j]
        for i in range(len(P)) for j in range(len(B))
    }
    dis_bf = {
        (B[i], F[j]): distance_bf_mat[i][j]
        for i in range(len(B)) for j in range(len(F))
    }
    dis_fr = {
        (F[i], R[j]): distance_fr_mat[i][j]
        for i in range(len(F)) for j in range(len(R))
    }
    dis_rd = {
        (R[i], D[j]): distance_rd_mat[i][j]
        for i in range(len(R)) for j in range(len(D))
    }

    #Costs
    tc_pb   = { (p,b): 2   for p in P for b in B }
    g_pb    = { (p,b):0.03 for p in P for b in B }

    tc_bf   = { (b,f): 3   for b in B for f in F }
    g_bf    = { (b,f):0.02 for b in B for f in F }

    tc_fr   = { (f,r): 4    for f in F for r in R }
    g_fr    = { (f,r):0.015 for f in F for r in R }

    tc_rd   = { (r,d): 5    for r in R for d in D }
    g_rd    = { (r,d):0.01  for r in R for d in D }

    # ---------------------------------
    # 6. BIG‐M
    # ---------------------------------
    Z = sum(A.values())


    # 9) Define decision variables…
    prob = pulp.LpProblem("InvBased_Network", pulp.LpMinimize)
    X_bh = pulp.LpVariable.dicts("X_bh", (B,H),    cat="Binary")
    X_fj = pulp.LpVariable.dicts("X_fj", (F,J),    cat="Binary")
    Y_pb = pulp.LpVariable.dicts("Y_pb", (P,B,T),  cat="Binary")
    Y_bf = pulp.LpVariable.dicts("Y_bf", (B,F,T),  cat="Binary")
    Y_fr = pulp.LpVariable.dicts("Y_fr", (F,R,T),  cat="Binary")
    Y_rd = pulp.LpVariable.dicts("Y_rd", (R,D,T),  cat="Binary")
    U_pb = pulp.LpVariable.dicts("U_pb", (P,B,T),  lowBound=0)
    U_bf = pulp.LpVariable.dicts("U_bf", (B,F,T),  lowBound=0)
    U_fr = pulp.LpVariable.dicts("U_fr", (F,R,T),  lowBound=0)
    U_rd = pulp.LpVariable.dicts("U_rd", (R,D,T),  lowBound=0)
    IN_b = pulp.LpVariable.dicts("IN_b",(B,T),     lowBound=0)
    IN_f = pulp.LpVariable.dicts("IN_f",(F,T),     lowBound=0)
    IN_r = pulp.LpVariable.dicts("IN_r",(R,T),     lowBound=0)


    # ---------------------------------
    # 4. OBJECTIVE (1.1–1.5)
    # ---------------------------------
    obj = []


    # (1.1) facility fixed + risk
    for b in B:
        for h in H:
            obj.append((F_bh[(b,h)] + epsilon_bh[(b,h)]*rc) * X_bh[b][h])
    for f in F:
        for j in J:
            obj.append((F_fj[(f,j)] + epsilon_fj[(f,j)]*rc) * X_fj[f][j])

    # (1.2) Procurement→Base
    for p in P:
        for b in B:
            for t in T:
                obj.append(tc_pb[(p,b)]*dis_pb[(p,b)]*U_pb[p][b][t])
                obj.append(g_pb[(p,b)]*rc*Y_pb[p][b][t])

    # (1.3) Base→Field
    for b in B:
        for f in F:
            for t in T:
                obj.append(tc_bf[(b,f)]*dis_bf[(b,f)]*U_bf[b][f][t])
                obj.append(g_bf[(b,f)]*rc*Y_bf[b][f][t])

    # (1.4) Field→Regional
    for f in F:
        for r in R:
            for t in T:
                obj.append(tc_fr[(f,r)]*dis_fr[(f,r)]*U_fr[f][r][t])
                obj.append(g_fr[(f,r)]*rc*Y_fr[f][r][t])

    # (1.5) Regional→Dest
    for r in R:
        for d in D:
            for t in T:
                obj.append(tc_rd[(r,d)]*dis_rd[(r,d)]*U_rd[r][d][t])
                obj.append(g_rd[(r,d)]*rc*Y_rd[r][d][t])

    prob += pulp.lpSum(obj), "Total_Cost_1_to_5"

    # ---------------------------------
    # 5. CONSTRAINTS
    # ---------------------------------

    # 2) supply at procurement
    for p in P:
        for t in T:
            prob += (
                pulp.lpSum(U_pb[p][b][t] for b in B)
                <= A[(p,t)],
                f"supply_{p}_{t}"
            )

    # 3+4+5) Procurement→Base link + assignment
    for p in P:
        for b in B:
            for t in T:
                prob += (U_pb[p][b][t] <= Z*Y_pb[p][b][t],
                         f"pb_couple_{p}_{b}_{t}")
                prob += (Y_pb[p][b][t] <= pulp.lpSum(X_bh[b][h] for h in H),
                         f"pb_assign_{p}_{b}_{t}")



    # 6 ) Base→Field link 
    for b in B:
        for f in F:
            for t in T:
                prob += (U_bf[b][f][t] <= Z*Y_bf[b][f][t],
                         f"bf_couple_{b}_{f}_{t}")
                prob += (Y_bf[b][f][t] <= pulp.lpSum(X_bh[b][h] for h in H),
                         f"bf_from_{b}_{f}_{t}")
                prob += (Y_bf[b][f][t] <= pulp.lpSum(X_fj[f][j] for j in J),
                         f"bf_to_{b}_{f}_{t}")

    # 11+12) Field→Regional
    for f in F:
        for r in R:
            for t in T:
                prob += (U_fr[f][r][t] <= Z*Y_fr[f][r][t],
                         f"fr_couple_{f}_{r}_{t}")
                prob += (Y_fr[f][r][t] <= pulp.lpSum(X_fj[f][j] for j in J),
                         f"fr_assign_{f}_{r}_{t}")

    # 14) Regional→Destination
    for r in R:
        for d in D:
            for t in T:
                prob += (U_rd[r][d][t] <= Z*Y_rd[r][d][t],
                         f"rd_couple_{r}_{d}_{t}")

    #-----------------------------------------------------            
    # 15) demand satisfaction
    for d in D:
        for t in T:
            prob += (
                pulp.lpSum(U_rd[r][d][t] for r in R)
                == L[(d,t)],
                f"demand_{d}_{t}"
            )

    # --- (16) Base inventory‐balance ---

    for b in B:
        for idx, t in enumerate(T):
            prev = 0 if idx == 0 else IN_b[b][T[idx-1]]
            prob += (
                prev
                + pulp.lpSum(U_pb[p][b][t] for p in P)
                - pulp.lpSum(U_bf[b][f][t] for f in F)
                == IN_b[b][t],
                f"inv_bal_base_{b}_{t}"
            )

    # --- (17) Field inventory‐balance ---
    for f in F:
        for idx, t in enumerate(T):
            prev = 0 if idx == 0 else IN_f[f][T[idx-1]]
            prob += (
                prev
                + pulp.lpSum(U_bf[b][f][t] for b in B)
                - pulp.lpSum(U_fr[f][r][t] for r in R)
                == IN_f[f][t],
                f"inv_bal_field_{f}_{t}"
            )

    # --- (18) Regional inventory‐balance ---
    for r in R:
        for idx, t in enumerate(T):
            prev = 0 if idx == 0 else IN_r[r][T[idx-1]]
            prob += (
                prev
                + pulp.lpSum(U_fr[f][r][t] for f in F)
                - pulp.lpSum(U_rd[r][d][t] for d in D)
                == IN_r[r][t],
                f"inv_bal_regional_{r}_{t}"
            )

    # --- (19) Base‐silo capacity ---
    for b in B:
        for t in T:
            prob += (
                IN_b[b][t]
                <= pulp.lpSum(cbh[(b,h)] * X_bh[b][h] for h in H),
                f"cap_base_{b}_{t}"
            )

    # --- (20) Field‐silo capacity ---
    for f in F:
        for t in T:
            prob += (
                IN_f[f][t]
                <= pulp.lpSum(cfj[(f,j)] * X_fj[f][j] for j in J),
                f"cap_field_{f}_{t}"
            )

    # --- (21) Regional‐warehouse capacity ---
    for r in R:
        for t in T:
            prob += (
                IN_r[r][t] <= cr[r],
                f"cap_regional_{r}_{t}"
            )

    # 22–23) at most one silo per site
    for b in B:
        prob += (pulp.lpSum(X_bh[b][h] for h in H) <= 1,
                 f"one_base_{b}")
    for f in F:
        prob += (pulp.lpSum(X_fj[f][j] for j in J) <= 1,
                 f"one_field_{f}")

    ###INVENTORY BALANCE CONSTRAINTS
    # 5') Base‐silo capacity on flow
    for b in B:
        for t in T:
            prob += (
                pulp.lpSum(U_pb[p][b][t] for p in P)
                <= pulp.lpSum(cbh[(b,h)] * X_bh[b][h] for h in H),
                f"cap_base_flow_{b}_{t}"
            )
    # 10') Field‐silo capacity on flow
    for f in F:
        for t in T:
            prob += (
                pulp.lpSum(U_bf[b][f][t] for b in B)
                <= pulp.lpSum(cfj[(f,j)] * X_fj[f][j] for j in J),
                f"cap_field_flow_{f}_{t}"
            )
    # 13') Regional‐warehouse capacity on flow
    for r in R:
        for t in T:
            prob += (
                pulp.lpSum(U_fr[f][r][t] for f in F)
                <= cr[r],
                f"cap_reg_flow_{r}_{t}"
            )

    # Solve the problem
    prob.solve(solver)

    # Store results
    if prob.status == pulp.LpStatusOptimal:
        objective_value = pulp.value(prob.objective)
        results.append({
            'Small Capacity': small_cap,
            'Medium Capacity': medium_cap,
            'Large Capacity': large_cap,
            'Objective Value': objective_value
        })
        print(f"Capacities (S/M/L): {small_cap}/{medium_cap}/{large_cap}, Objective: {objective_value}")
    else:
        print(f"No optimal solution found for capacities: {small_cap}/{medium_cap}/{large_cap}")

# Create results table
results_df = pd.DataFrame(results)
print("\nSensitivity Analysis Results:")
print(results_df.to_string(index=False))

# Plot results
plt.figure(figsize=(10, 6))
plt.plot(results_df['Small Capacity'], results_df['Objective Value'], 
         marker='o', linestyle='-', linewidth=2, label='Based on Small Capacity')
plt.xlabel('Small Silo Capacity (Medium=+500, Large=+1800)')
plt.ylabel('Total Cost (Objective Value)')
plt.title('Sensitivity Analysis: Impact of Field Silo Capacities on Total Cost')
plt.grid(True)
plt.legend()
plt.show()

# Save results to CSV
results_df.to_csv('field_silo_sensitivity_results.csv', index=False)
