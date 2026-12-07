import numpy as np

def generate_data(N):
    np.random.seed(42)
    X = np.random.uniform(1000, 1500, size=(N, 1)) # форма (500, 1)
    noise = np.random.normal(0, 100, size=(N, 1))  # шум
    Y = 2.0 * X + 1.0 + noise
    return X, Y


# --- Обычная регрессия ---
def numpy_ols(X, Y):
    # Матричная формула: w = (X^T X)^(-1) X^T Y
    # np.linalg.lstsq - самый надежный способ в numpy решить это
    # Добавляем столбец из единиц для свободного члена (bias)
    X_b = np.c_[np.ones((X.shape[0], 1)), X]
    w, _, _, _ = np.linalg.lstsq(X_b, Y, rcond=None)
    y_pred = X_b @ w
    return y_pred

'''
X.shape[0] — узнает количество стро
np.ones((..., 1)) — создает матрицу из единиц
np.c_[...] — склеивает массивы по столбцам
'''