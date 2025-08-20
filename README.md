# Supply Chain Network Optimization

A comprehensive supply chain optimization project that implements multiple solution approaches for a multi-echelon inventory-based network design problem. The project includes exact optimization using PuLP, metaheuristic approaches using PSO and GLNPSO, and sensitivity analysis capabilities.

## 📋 Table of Contents

- [Overview](#overview)
- [Problem Description](#problem-description)
- [Solution Approaches](#solution-approaches)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Features](#features)
- [Contributing](#contributing)

## 🎯 Overview

This project addresses a complex supply chain network design problem involving:
- **Multi-echelon structure**: Procurement → Base Silos → Field Silos → Regional Warehouses → Destinations
- **Facility location decisions**: Optimal placement and sizing of storage facilities
- **Flow optimization**: Efficient routing of products through the network
- **Risk management**: Incorporation of risk costs in transportation and facility operations
- **Inventory management**: Multi-period inventory balancing with capacity constraints

## 📊 Problem Description

### Network Structure
- **8 Procurement Centers** (P1-P8): Supply sources with time-varying capacity
- **15 Base Silo Locations** (B1-B15): Potential intermediate storage facilities
- **15 Field Silo Locations** (F1-F15): Potential field storage facilities  
- **5 Regional Warehouses** (R1-R5): Distribution centers
- **4 Destination Warehouses** (D1-D4): Final delivery points

### Facility Sizing Options
- **Base Silos**: Small (1000), Medium (1500), Large (2000) capacity units
- **Field Silos**: Small (2000), Medium (2500), Large (3800) capacity units
- **Regional Warehouses**: Fixed capacity of 1500 units each

### Cost Components
1. **Fixed Costs**: Facility establishment costs based on size
2. **Transportation Costs**: Distance-based shipping costs between echelons
3. **Risk Costs**: Risk premiums for transportation links and facility operations
4. **Inventory Holding Costs**: Storage costs at each facility level

## 🔧 Solution Approaches

### 1. Exact Optimization (PuLP.py)
- **Method**: Mixed Integer Linear Programming (MILP)
- **Solver**: CBC (Coin-or Branch and Cut)
- **Features**: Guaranteed optimal solution for smaller instances
- **Time Limit**: 30 seconds default

### 2. Particle Swarm Optimization (PSO.py)
- **Method**: Standard PSO with parallel fitness evaluation
- **Parameters**: 50 particles, 20 iterations
- **Features**: Good balance between solution quality and computational time
- **Parallelization**: Multi-core processing for fitness evaluations

### 3. Global-Local Neighborhood PSO (GLNPSO.py)
- **Method**: Enhanced PSO with local and neighbor best guidance
- **Parameters**: 50 particles, 3 iterations (configurable)
- **Features**: Improved exploration through neighborhood topology
- **Parallelization**: Multi-core processing support

### 4. Sensitivity Analysis (main.py, sensitivity.py)
- **Demand Sensitivity**: Impact of varying customer demand
- **Capacity Sensitivity**: Effect of different silo capacities
- **Risk Cost Sensitivity**: Influence of risk coefficient changes

## 📁 Project Structure

```
code/
├── PuLP.py                              # Exact MILP solution
├── PSO.py                               # Particle Swarm Optimization
├── GLNPSO.py                           # Global-Local Neighborhood PSO
├── main.py                             # Field silo capacity sensitivity analysis
├── sensitivity.py                      # General sensitivity analysis framework
├── demand_sensitivity_results.csv     # Demand variation results
├── field_silo_sensitivity_results.csv # Capacity variation results
├── risk_cost_sensitivity_results.csv  # Risk cost variation results
└── sensitivity_analysis_results.csv   # General sensitivity results
```

## 🚀 Installation

### Prerequisites
```bash
pip install pulp
pip install networkx
pip install matplotlib
pip install pandas
pip install seaborn
pip install numpy
pip install scipy
```

### Clone Repository
```bash
git clone <repository-url>
cd LogDesProject/code
```

## 💻 Usage

### 1. Exact Solution
```bash
python PuLP.py
```
- Provides optimal solution with detailed facility locations and flow patterns
- Generates network visualization
- Shows activated facilities and flow distributions

### 2. PSO Optimization
```bash
python PSO.py
```
- Runs standard PSO algorithm
- Displays convergence progress
- Outputs best solution found with network visualization

### 3. GLNPSO Optimization
```bash
python GLNPSO.py
```
- Executes enhanced PSO with neighborhood topology
- Shows iteration-by-iteration improvements
- Provides detailed solution analysis

### 4. Sensitivity Analysis
```bash
python main.py          # Field silo capacity sensitivity
python sensitivity.py   # General demand sensitivity
```

## 📈 Results

### Performance Comparison
| Method | Best Solution | Computation Time | Solution Quality |
|--------|---------------|------------------|------------------|
| MILP   | 13,639,540   | ~30s            | Optimal          |
| PSO    | ~13,640,000  | ~5-10 mins      | Near-optimal     |
| GLNPSO | ~13,640,000  | ~2-5 mins       | Near-optimal     |

### Sensitivity Insights
- **Demand Sensitivity**: Linear relationship between demand and total cost
- **Capacity Sensitivity**: Diminishing returns with increased silo capacity
- **Risk Sensitivity**: Minimal impact of risk coefficient variations

### Key Findings
1. **Facility Selection**: Optimal solutions typically select 3-5 base silos and 4-6 field silos
2. **Flow Patterns**: Hub-and-spoke distribution with strategic intermediate storage
3. **Scalability**: Metaheuristic approaches handle larger instances effectively
4. **Robustness**: Solutions remain stable across parameter variations

## ✨ Features

### Optimization Features
- ✅ Multi-objective cost minimization
- ✅ Capacity-constrained facility location
- ✅ Multi-period inventory balancing
- ✅ Risk-aware transportation planning
- ✅ Parallel processing support

### Analysis Features
- ✅ Comprehensive sensitivity analysis
- ✅ Interactive network visualization
- ✅ Convergence monitoring
- ✅ Performance benchmarking
- ✅ Results export to CSV

### Visualization Features
- ✅ Network flow diagrams
- ✅ Convergence plots
- ✅ Sensitivity charts
- ✅ Facility location maps
- ✅ Cost breakdown analysis

## 🔧 Configuration

### Algorithm Parameters
```python
# PSO Parameters
N_PARTICLES = 50        # Number of particles
MAX_ITER = 20          # Maximum iterations
W = 0.7                # Inertia weight
C1 = 1.5               # Cognitive acceleration
C2 = 1.5               # Social acceleration

# GLNPSO Additional Parameters
C_L = 1.0              # Local best acceleration
C_N = 1.0              # Neighbor best acceleration
K_NEIGHBORS = 5        # Neighborhood size
```

### Problem Parameters
```python
# Capacity Settings
cbh = {(b,h): capacity}  # Base silo capacities
cfj = {(f,j): capacity}  # Field silo capacities
cr = {r: 1500}          # Regional warehouse capacities

# Cost Parameters
rc = 50                 # Risk cost coefficient
tc_* = {(): cost}      # Transportation costs
F_* = {(): cost}       # Fixed facility costs
```

## 📊 Output Files

- `demand_sensitivity_results.csv`: Demand variation analysis
- `field_silo_sensitivity_results.csv`: Capacity sensitivity results
- `risk_cost_sensitivity_results.csv`: Risk coefficient analysis
- `sensitivity_analysis_results.csv`: General sensitivity outcomes

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📚 References

- PuLP: Python Linear Programming Library
- NetworkX: Network Analysis Library
- Particle Swarm Optimization: Kennedy & Eberhart (1995)
- Supply Chain Network Design: Chopra & Meindl

## 🎯 Future Enhancements

- [ ] Multi-objective optimization (cost vs. service level)
- [ ] Stochastic demand modeling
- [ ] Dynamic facility opening/closing decisions
- [ ] Integration with real-world GIS data
- [ ] Machine learning-based demand forecasting
- [ ] Sustainability metrics incorporation

---

**Author**: [Your Name]  
**Last Updated**: [Current Date]  
**Version**: 1.0.0
