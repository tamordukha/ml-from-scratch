import numpy as np

def generate_data(N):
    np.random.seed(42)
    X = np.random.uniform(1000, 1500, size=(N, 1)) # форма (500, 1)
    noise = np.random.normal(0, 100, size=(N, 1))  # шум
    Y = 2.0 * X + 1.0 + noise
    return X, Y