# ----------------------------------------------------------
# Quantum Kernel Prototype for V2V Anomaly Detection
# ----------------------------------------------------------

# Import qiskit packages required for building quantum circuits
from qiskit.circuit import Parameter, ParameterVector, QuantumCircuit
from qiskit.circuit.library import unitary_overlap

# StatevectorSampler used for estimating the quantum kernel
from qiskit.primitives import StatevectorSampler

# ----------------------------------------------------------
# Step 1: Map classical V2V communication data into quantum states
# ----------------------------------------------------------

# This dataset simulates V2V communication features.
# You can replace it later with real V2V traffic (e.g., CAN bus, DSRC, or C-V2X logs).
# !wget https://raw.githubusercontent.com/qiskit-community/prototype-quantum-kernel-training/main/data/dataset_graph7.csv

import pandas as pd
import numpy as np

def get_v2v_training_data():
    """
    Load the dataset and reinterpret it as V2V communication patterns.
    Each row represents extracted V2V features.
    The last column (+1 / -1) represents:
        +1  --> Normal communication
        -1  --> Suspicious/malicious pattern (possible attack)
    """
    df = pd.read_csv("dataset_graph7.csv", sep=",", header=None)

    # Use a small subset (20 samples) for the quantum kernel test
    v2v_data = df.values[:20, :]
    ind = np.argsort(v2v_data[:, -1])  # Sort by label
    X_train = v2v_data[ind][:, :-1]    # V2V features

    return X_train

# Prepare training data
X_train = get_v2v_training_data()

# Number of samples
num_samples = np.shape(X_train)[0]

# ----------------------------------------------------------
# Step 2: Build a quantum feature map for V2V patterns
# ----------------------------------------------------------

num_features = np.shape(X_train)[1]
num_qubits = int(num_features / 2)

# Entanglement structure (kept as original)
entangler_map = [[0, 2], [3, 4], [2, 5], [1, 4], [2, 3], [4, 6]]

fm = QuantumCircuit(num_qubits)
training_param = Parameter("θ")
feature_params = ParameterVector("x", num_qubits * 2)

# Encode a global trainable parameter
fm.ry(training_param, fm.qubits)

# Entangle qubits (captures correlations in V2V traffic)
for cz in entangler_map:
    fm.cz(cz[0], cz[1])

# Encode V2V feature values as rotations
for i in range(num_qubits):
    fm.rz(-2 * feature_params[2 * i + 1], i)
    fm.rx(-2 * feature_params[2 * i], i)

# ----------------------------------------------------------
# Step 3: Compute quantum similarity between two V2V samples
# ----------------------------------------------------------

# Pick two V2V communication patterns (index 14 and 19)
# These could represent: normal vs malicious communication
x1 = 14
x2 = 19

unitary1 = fm.assign_parameters(list(X_train[x1]) + [np.pi / 2])
unitary2 = fm.assign_parameters(list(X_train[x2]) + [np.pi / 2])

# Build the overlap (kernel) circuit
overlap_circ = unitary_overlap(unitary1, unitary2)
overlap_circ.measure_all()

# ----------------------------------------------------------
# Step 4: Execute using the StatevectorSampler
# ----------------------------------------------------------

num_shots = 10_000
sampler = StatevectorSampler()

counts = (
    sampler.run([overlap_circ], shots=num_shots)
    .result()[0]
    .data.meas.get_int_counts()
)

# Quantum kernel value (probability of measuring |0>)
kernel_similarity = counts.get(0, 0.0) / num_shots

print("Quantum Kernel Similarity (V2V Sample", x1, "vs", x2, "):", kernel_similarity)
