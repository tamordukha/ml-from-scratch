import numpy as np
import matplotlib.pyplot as plt
import time

def generate_data(N=500):
    np.random.seed(42)
    X = np.random.uniform(1000, 1500, size=(N, 1)) # форма (500, 1)
    noise = np.random.normal(0, 200, size=(N, 1))  # шум
    Y = 2.0 * X + 1.0 + noise
    return X, Y


def evaluate(y_true, y_pred):
    n = len(y_true)
    mean_y = y_true.mean(axis=0)

    # 1. MSE и RMSE (на сколько в среднем ошибается линия)
    mse = np.sum((y_pred - y_true) ** 2) / n
    rmse = np.sqrt(mse)

    # 2. R^2 (насколько хорошо линия описывает данные, от 0 до 1)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - mean_y) ** 2)
    # Детерминация показывает насколько сильно поведение Y определяется переменной X. Это доля ошибки, которая осталась у модели по сравнению с арифм. Y
    r2 = 1 - (ss_res / ss_tot)

    return rmse, r2


# --- Пробует разную длину шагов (lr) ----
def gd_experiment(func, lrs=(0.001, 0.01, 0.1, 1.0), epochs=100):
    results = {}

    for lr in lrs:
        y_pred, losses = func(lr=lr, epochs=epochs)
        results[lr] = losses

    return results


def run_with_timer(func, name):
    start = time.perf_counter()
    result = func()
    elapsed = time.perf_counter() - start
    print(f"{name} Затраченное время: {elapsed:.6f} сек.")
    return result, elapsed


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
X.shape[0] — узнает количество строк
np.ones((..., 1)) — создает матрицу из единиц
np.c_[...] — склеивает массивы по столбцам
'''

# --- Регрессия с Gradient descent ---
def numpy_gd(X, Y, N, epochs=100, lr=0.01):
    X_mean = X.mean(axis=0)  # или просто X.mean()
    X_std = X.std(axis=0) # sigma
    X_flat = (X - X_mean) / X_std

    w = np.zeros((1, 1)) # [[0.]]
    b = 0.0
    losses = []

    for epoch in range(epochs):
        y_pred = X_flat @ w + b
        error = y_pred - Y

        dw = (2 / N) * (X_flat.T @ error) # .T - переворот матрицы (было 2х3, стало 3х2)
        db = (2 / N) * np.sum(error)

        w = w - lr * dw
        b = b - lr * db

        if epoch % 10 == 0:
            mse = np.mean(error ** 2)
            losses.append(mse)

    y_pred = X_flat @ w + b
    return y_pred, losses


# --- Регрессия с Stochastic Gradient descent ---
def numpy_sgd(X, Y, N, epochs=100, lr=0.01, decay=0.95):
    X_mean = X.mean(axis=0)  # или просто X.mean()
    X_std = X.std(axis=0) # sigma
    X_flat = (X - X_mean) / X_std

    w = np.zeros((1, 1)) # [[0.]]
    b = 0.0
    losses = []

    indices = np.arange(N) # Массив [0, 1, 2, ..., N-1]

    for epoch in range(epochs):
        np.random.shuffle(indices) # Перемешиваем индексы

        for i in indices:
            xi = X_flat[i].reshape(1, -1) # [[..]]
            yi = Y[i].reshape(1, -1)

            y_pred = xi @ w + b
            error = y_pred - yi

            dw = 2 * (xi.T @ error)
            db = 2 * np.sum(error)

            w = w - lr * dw
            b = b - lr * db

        lr *= decay

        if epoch % 10 == 0:
            y_pred_all = X_flat @ w + b
            mse = np.mean((y_pred_all - Y) ** 2)
            losses.append(mse)

    y_pred = X_flat @ w + b
    return y_pred, losses


# --- Регрессия с Mini-Batch Gradient descent ---
def numpy_mbgd(X, Y, N, epochs=100, lr=0.01, decay=0.95, batch_size=32):
    X_mean = X.mean(axis=0)  # или просто X.mean()
    X_std = X.std(axis=0) # sigma
    X_flat = (X - X_mean) / X_std

    w = np.zeros((1, 1)) # [[0.]]
    b = 0.0
    losses = []

    indices = np.arange(N) # Массив [0, 1, 2, ..., N-1]

    for epoch in range(epochs):
        np.random.shuffle(indices) # Перемешиваем индексы

        for i in range(0, N, batch_size):
            batch_idx = indices[i : i + batch_size]
            len_current_batch = len(batch_idx)

            xbi = X_flat[batch_idx]
            ybi = Y[batch_idx]

            y_pred = xbi @ w + b
            error = y_pred - ybi

            dw = (2 / len_current_batch) * (xbi.T @ error)
            db = (2 / len_current_batch) * np.sum(error)

            w = w - lr * dw
            b = b - lr * db

        lr *= decay

        if epoch % 10 == 0:
            y_pred_all = X_flat @ w + b
            mse = np.mean((y_pred_all - Y) ** 2)
            losses.append(mse)

    y_pred = X_flat @ w + b
    return y_pred, losses


def plot_results(X, Y, y_base, y_compare=None, compare_label=''):
    plt.scatter(X, Y, color='blue', s=15, label='Исходные данные')
    plt.plot(X, y_base, color='red', linewidth=2.5, label='Обычная регрессия (OLS)')
    if y_compare is not None and len(y_compare) > 0:
        plt.plot(X, y_compare, color='green', linestyle='--', linewidth=2, label=compare_label)
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.show()


def plot_loss(losses, title="График падения ошибки (Loss Curve)"):
    epochs_axis = [i * 10 for i in range(len(losses))]

    plt.figure(figsize=(8, 4))
    plt.plot(epochs_axis, losses, color='purple', linewidth=2, label='MSE Loss')
    plt.title(title)
    plt.xlabel('Эпоха (Epoch)')
    plt.ylabel('Ошибка (MSE)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.show()


def plot_lr_experiment(results): 
    for lr, losses in results.items():
        plt.plot(losses, label=f'lr={lr}')
    plt.yscale('log')
    plt.xlabel('epoch')
    plt.ylabel('MSE (log scale)')
    plt.legend()
    plt.title('GD: loss vs epoch для разных learning rate')
    plt.show()