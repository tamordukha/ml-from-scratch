import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import math
import time

def generate_data(N=500, low=1000.0, high=1500.0, noise=200.0, n_features=1, useful_features=0):
    np.random.seed(42)
    X = np.random.uniform(low, high, size=(N, n_features))

    if useful_features == 0:
        useful_features = n_features # по умолчанию все полезны

    # Создаем случайные истинные веса для полезных признаков, например [2.0, -1.5, ...]
    true_weights = np.zeros((n_features, 1))
    true_weights[:useful_features] = np.random.uniform(1.0, 5.0, size=(useful_features, 1))

    noise = np.random.normal(0, noise, size=(N, 1))
    Y = X @ true_weights + 1.0 + noise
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
def gd_experiment(X_train, Y_train, X_test, func, alpha=0.0, lrs=(0.001, 0.01, 0.1, 1.0)):
    results = {}

    for lr in lrs:
        _, _, losses, _ = func(X_train, Y_train, X_test, alpha=alpha, lr=lr)
        results[lr] = losses

    return results


def run_with_timer(func, name):
    start = time.perf_counter()
    result = func()
    elapsed = time.perf_counter() - start
    print(f"{name} Затраченное время: {elapsed:.6f} сек.")
    return result, elapsed

'''
Регуляризация
Lasso (L1) — добавляет + alpha * sum(abs(w)). Штрафует так, что часть весов становится ровно нулем.
Это автоматический отбор признаков (feature selection).

Ridge (L2) — добавляет к функции потерь + alpha * sum(w**2). Штрафует большие веса,
«сжимает» их, но не обнуляет. Помогает при мультиколлинеарности и переобучении.

alpha — штраф за большие веса
alpha=0 это без регуляризации
'''


# --- Обычная регрессия с питоновским умножением матриц ---
def numpy_ols_naive(X_train, Y_train, X_test, **kwargs):
    # --- Train ---
    X_b_train = np.c_[np.ones((X_train.shape[0], 1)), X_train] # Добавляет столбец единиц
    XTX = X_b_train.T @ X_b_train # Считаем X^T X
    
    # Считает обратную матрицу (тут может быть ошибка, если матрица вырождена)
    XTX_inv = np.linalg.pinv(XTX) # Используем pinv (псевдообратную), чтобы не упасть с ошибкой
    w = XTX_inv @ X_b_train.T @ Y_train
    
    y_pred_train = X_b_train @ w

    # --- Test ---
    X_b_test = np.c_[np.ones((X_test.shape[0], 1)), X_test]
    y_pred_test = X_b_test @ w

    return y_pred_train, y_pred_test, w


# --- Обычная регрессия ---
def numpy_ols(X_train, Y_train, X_test, **kwargs):
    # Матричная формула: w = (X^T X)^(-1) X^T Y
    # np.linalg.lstsq - самый надежный способ в numpy решить это
    # Добавляем столбец из единиц для свободного члена (bias)

    # --- Train ---
    X_b_train = np.c_[np.ones((X_train.shape[0], 1)), X_train]
    w, _, _, _ = np.linalg.lstsq(X_b_train, Y_train, rcond=None)
    y_pred_train = X_b_train @ w

    # --- Test ---
    X_b_test = np.c_[np.ones((X_test.shape[0], 1)), X_test]
    y_pred_test = X_b_test @ w

    return y_pred_train, y_pred_test, w

'''
X.shape[0] — узнает количество строк
np.ones((..., 1)) — создает матрицу из единиц
np.c_[...] — склеивает массивы по столбцам
'''

# sklearn.linear_model.Ridge(alpha=...)
# --- Обычная регрессия с регуляризацией Ridge ---
def numpy_ols_ridge(X_train, Y_train, X_test, alpha=1.0, **kwargs):
    # --- Train ---
    X_b_train = np.c_[np.ones((X_train.shape[0], 1)), X_train]
    print(f"DEBUG: alpha={alpha}, X_b shape={X_b_train.shape}")

    # Вместо lstsq решаем (X^T X + alpha * I) w = X^T Y
    # Но единицы в первом столбце не штрафуем (bias не регуляризуется)
    n = X_b_train.shape[1]
    reg = alpha * np.eye(n)
    reg[0, 0] = 0  # не штрафуем bias
    w = np.linalg.solve(X_b_train.T @ X_b_train + reg, X_b_train.T @ Y_train)
    y_pred_train = X_b_train @ w

    # --- Test ---
    X_b_test = np.c_[np.ones((X_test.shape[0], 1)), X_test]
    y_pred_test = X_b_test @ w

    return y_pred_train, y_pred_test, w


# --- Регрессия с Gradient descent ---
def numpy_gd(X_train, Y_train, X_test, epochs=100, lr=0.01, alpha=0.0, **kwargs):
    # -- Train --
    N = len(Y_train)
    n_features = X_train.shape[1]

    X_mean = X_train.mean(axis=0)  # или просто X.mean()
    X_std = X_train.std(axis=0) # sigma
    X_flat = (X_train - X_mean) / X_std

    Y_mean = Y_train.mean()
    Y_std = Y_train.std()
    Y_flat = (Y_train - Y_mean) / Y_std

    X_test_flat = (X_test - X_mean) / X_std

    w = np.zeros((n_features, 1))
    b = 0.0 # ()
    losses = []

    for epoch in range(epochs):
        y_pred = X_flat @ w + b
        error = y_pred - Y_flat

        # .T - переворот матрицы (было 2х3, стало 3х2)
        dw = (2 / N) * (X_flat.T @ error) + (2 * alpha / N) * w # <- штраф Ridge / N для gd
        db = (2 / N) * np.sum(error)

        w = w - lr * dw
        b = b - lr * db

        mse = np.mean(error ** 2)
        losses.append(mse)

    y_pred_train_flat = X_flat @ w + b # Нормаированный предикт
    y_pred_train = y_pred_train_flat * Y_std + Y_mean

    # -- Test --
    y_pred_test_flat = X_test_flat @ w + b # Нормаированный предикт
    y_pred_test = y_pred_test_flat * Y_std + Y_mean

    w_orig = w / X_std.reshape(-1, 1) * Y_std
    b_orig = b - np.sum((X_mean / X_std).reshape(-1, 1) * w) * Y_std + Y_mean

    weights = np.vstack([[b_orig], w_orig]) # надо превратить из скаляр (1) в матрицу (1, 1) и тогда уже склеить

    return y_pred_train, y_pred_test, losses, weights


# --- Регрессия с Stochastic Gradient descent ---
def numpy_sgd(X_train, Y_train, X_test, epochs=100, lr=0.01, decay=0.95, alpha=0.0, **kwargs):
    # -- Train --
    N = len(Y_train)
    n_features = X_train.shape[1]

    X_mean = X_train.mean(axis=0)  # или просто X.mean()
    X_std = X_train.std(axis=0) # sigma
    X_flat = (X_train - X_mean) / X_std

    Y_mean = Y_train.mean()
    Y_std = Y_train.std()
    Y_flat = (Y_train - Y_mean) / Y_std

    X_test_flat = (X_test - X_mean) / X_std

    w = np.zeros((n_features, 1)) # [[0., ...]]
    b = 0.0
    losses = []

    indices = np.arange(N) # Массив [0, 1, 2, ..., N-1]

    for epoch in range(epochs):
        np.random.shuffle(indices) # Перемешиваем индексы

        for i in indices:
            xi = X_flat[i].reshape(1, -1) # [[..]]
            yi = Y_flat[i].reshape(1, -1)

            y_pred = xi @ w + b
            error = y_pred - yi

            dw = 2 * (xi.T @ error) + (2 * alpha / N) * w # <- штраф Ridge / N для gd
            db = 2 * np.sum(error)

            w = w - lr * dw
            b = b - lr * db

        lr *= decay

        y_pred_all = X_flat @ w + b
        mse = np.mean((y_pred_all - Y_flat) ** 2)
        losses.append(mse)

    y_pred_train_flat = X_flat @ w + b # Нормаированный предикт
    y_pred_train = y_pred_train_flat * Y_std + Y_mean

    # -- Test --
    y_pred_test_flat = X_test_flat @ w + b # Нормаированный предикт
    y_pred_test = y_pred_test_flat * Y_std + Y_mean

    w_orig = w / X_std.reshape(-1, 1) * Y_std
    b_orig = b - np.sum((X_mean / X_std).reshape(-1, 1) * w) * Y_std + Y_mean

    weights = np.vstack([[b_orig], w_orig]) # надо превратить из скаляр (1) в матрицу (1, 1) и тогда уже склеить

    return y_pred_train, y_pred_test, losses, weights


# --- Регрессия с Mini-Batch Gradient descent ---
def numpy_mbgd(X_train, Y_train, X_test, epochs=100, lr=0.01, decay=0.95, batch_size=32, alpha=0.0, **kwargs):
    # -- Train --
    N = len(Y_train)
    n_features = X_train.shape[1]

    X_mean = X_train.mean(axis=0)  # или просто X.mean()
    X_std = X_train.std(axis=0) # sigma
    X_flat = (X_train - X_mean) / X_std

    Y_mean = Y_train.mean()
    Y_std = Y_train.std()
    Y_flat = (Y_train - Y_mean) / Y_std

    X_test_flat = (X_test - X_mean) / X_std

    w = np.zeros((n_features, 1)) # [[0., ...]]
    b = 0.0
    losses = []

    indices = np.arange(N) # Массив [0, 1, 2, ..., N-1]

    for epoch in range(epochs):
        np.random.shuffle(indices) # Перемешиваем индексы

        for i in range(0, N, batch_size):
            batch_idx = indices[i : i + batch_size]
            len_current_batch = len(batch_idx)

            xbi = X_flat[batch_idx]
            ybi = Y_flat[batch_idx]

            y_pred = xbi @ w + b
            error = y_pred - ybi

            dw = (2 / len_current_batch) * (xbi.T @ error) + (2 * alpha / N) * w # <- штраф Ridge / N для gd
            db = (2 / len_current_batch) * np.sum(error)

            w = w - lr * dw
            b = b - lr * db

        lr *= decay

        y_pred_all = X_flat @ w + b
        mse = np.mean((y_pred_all - Y_flat) ** 2)
        losses.append(mse)

    y_pred_train_flat = X_flat @ w + b # Нормаированный предикт
    y_pred_train = y_pred_train_flat * Y_std + Y_mean

    # -- Test --
    y_pred_test_flat = X_test_flat @ w + b # Нормаированный предикт
    y_pred_test = y_pred_test_flat * Y_std + Y_mean

    w_orig = w / X_std.reshape(-1, 1) * Y_std
    b_orig = b - np.sum((X_mean / X_std).reshape(-1, 1) * w) * Y_std + Y_mean

    weights = np.vstack([[b_orig], w_orig]) # надо превратить из скаляр (1) в матрицу (1, 1) и тогда уже склеить

    return y_pred_train, y_pred_test, losses, weights


def plot_results(X, Y, w_base, y_base, w_compare=None, y_compare=None, compare_label=''):
    n_features = X.shape[1]

    if n_features == 1:
        plt.scatter(X, Y, color='blue', s=15, label='Исходные данные')
        plt.plot(X, y_base, color='red', linewidth=2.5, label='Обычная регрессия (OLS)')
        if y_compare is not None and len(y_compare) > 0:
            plt.plot(X, y_compare, color='green', linestyle='--', linewidth=2, label=compare_label)
        plt.xlabel('X')
        plt.ylabel('y')
        plt.legend()
        plt.show()

    elif n_features == 2 and w_base is not None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(X[:, 0], X[:, 1], Y, s=5, color='blue', label='Исходные данные')

        X1, X2 = np.meshgrid(
            np.linspace(X[:, 0].min(), X[:, 0].max(), 20),
            np.linspace(X[:, 1].min(), X[:, 1].max(), 20)
        )

        b_base = w_base[0, 0]
        w1_base = w_base[1, 0]
        w2_base = w_base[2, 0]

        Y_pred_surface_base = w1_base*X1 + w2_base*X2 + b_base # k1 * X1 + k2 * X2 + b
        ax.plot_surface(X1, X2, Y_pred_surface_base, color='red', alpha=0.5)

        if w_compare is not None:
            b_compare = w_compare[0, 0]
            w1_compare = w_compare[1, 0]
            w2_compare = w_compare[2, 0]

            Y_pred_surface_compare = w1_compare*X1 + w2_compare*X2 + b_compare
            ax.plot_surface(X1, X2, Y_pred_surface_compare, color='green', linestyle='--', alpha=0.75)

        ax.set_xlabel('X1')
        ax.set_ylabel('X2')
        ax.set_zlabel('y')
        ax.legend()
        plt.show()


def plot_loss(losses, title="График падения ошибки (Loss Curve)"):
    epochs_axis = [i for i in range(len(losses))]

    plt.figure(figsize=(8, 4))
    plt.plot(epochs_axis, losses, color='purple', linewidth=2, label='MSE Loss')
    plt.title(title)
    plt.yscale('log')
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


def parse_args(raw_input, allowed_keys=None):
    FLAGS = {"--lr", "-p", "--plot-lr"}

    if not allowed_keys:
        allowed_keys = {"lr", "epochs", "decay", "batch_size", "alpha"}

    if not raw_input or not raw_input.strip():
        return "", {}, False

    plot_lr = False
    params = {}
    remaining_tokens = []

    for token in raw_input.split():
        if token in FLAGS:
            plot_lr = True
            continue
        
        if "=" in token:
            key, value = token.split("=")
            if key in allowed_keys:
                try:
                    params[key] = float(value) if '.' in value else int(value)
                    continue
                except ValueError:
                    pass
        
        remaining_tokens.append(token)

    command = " ".join(remaining_tokens)
    return command, params, plot_lr


def update_data_params(raw_input, current_data_params):
    DATA_KEYS = current_data_params.keys()
    args_str = raw_input.replace("set data", "").strip()

    if not args_str:
        return current_data_params

    _, new_params, _ = parse_args(args_str, allowed_keys=DATA_KEYS)

    updated = current_data_params.copy()
    updated.update(new_params)
    
    updated['N'] = int(updated.get('N', 500))
    updated['low'] = float(updated.get('low', 1000.0))
    updated['high'] = float(updated.get('high', 1500.0))
    updated['noise'] = float(updated.get('noise', 200.0))
    updated['n_features'] = int(updated.get('n_features', 1))
    updated['train_size'] = float(updated.get('train_size', 0.8))
    updated['useful_features'] = int(updated.get('useful_features', 0))
    
    print(f"Data configured: {updated}")
    return updated


def reset_data_params(raw_input, current_data_params):
    DATA_KEYS = current_data_params.keys()
    base_params = {"N": 500, "low": 1000, "high": 1500, "noise": 200, "n_features":1, "train_size": 0.8, "useful_features": 0}

    args_str = raw_input.replace("reset data", "").strip()

    if not args_str:
        return base_params

    updated = current_data_params.copy()

    for key in args_str.split():
        if key in base_params:
            updated[key] = base_params[key]
        
    print(f"Data configured cleared: {updated}")
    return updated


def set_base_func(raw_input, commands):
    base_name = raw_input.removeprefix("set baseline").strip()

    if base_name in commands:
        base_fn = commands[base_name][0]
        for k, (_, gd_fn, label) in commands.items():
            if gd_fn is not None:
                commands[k] = (base_fn, gd_fn, label)
        print(f"Base function set to: {base_name}")
    else:
        valid = [k for k in commands if "ols" in k]
        print(f"Unknown OLS variant. Available: {', '.join(valid)}")


def main():
    print("\n====== LINEAR REGRESSION ======")
    print("- ols naive (classic formula, uses pinv)")
    print("- ols ridge (L2-regularized, via solve)")
    print("- ols       (exact analytical formula)")
    print("- gd        (full dataset per step)")
    print("- sgd       (1 random sample per step)")
    print("- mbgd      (small batches per step)")

    print("\nOptions:")
    print("  --lr, -p, --plot-lr  (add to any GD command to see learning rate experiment)")

    print("\nCommands:")
    print("  set baseline <ols>   (choose OLS variant used as BASE for comparison)")
    print("  set data <params>    (configure dataset, persists during session)")
    print("  reset data <params>  (clear saved dataset, revert to defaults)")
    print("  <model> <params>     (train a model with specific hyperparameters)")
    print("  exit")

    print("\nAvailable parameters:")
    print("  Data:  N=500   low=1000   high=1500  noise=200     n_features=1 train_size=0.8 useful_features=10")
    print("  Model: lr=0.01 epochs=100 decay=0.95 batch_size=32 alpha=0.01")
    
    print("\nExamples:")
    print("  set data N=1000 low=500 high=1000")
    print("  gd lr=0.05 epochs=200")
    print("  sgd --lr\n")

    commands = {
        "ols naive": (numpy_ols_naive, None,       ""),
        "ols ridge": (numpy_ols_ridge, None,       ""),
        "ols":       (numpy_ols,       None,       ""),
        "gd":        (numpy_ols,       numpy_gd,   "GD"),
        "sgd":       (numpy_ols,       numpy_sgd,  "SGD"),
        "mbgd":      (numpy_ols,       numpy_mbgd, "MBGD")
    }

    data_params = {"N": 500, "low": 1000, "high": 1500, "noise": 200, "n_features": 1, "train_size": 0.8, "useful_features": 0}

    while True:

        raw_input = input("\nEnter command: ").strip()
        if raw_input == "exit":
            break

        if raw_input.startswith("set data"):
            data_params = update_data_params(raw_input, data_params)
            continue

        if raw_input.startswith("reset data"):
            data_params = reset_data_params(raw_input, data_params)
            continue

        if raw_input.startswith("set baseline"):
            set_base_func(raw_input, commands)
            continue

        command, kwargs, plot_lr = parse_args(raw_input)
        if command not in commands:
            print("Try again.")
            continue

        # Берем N из data_params
        gen_params = data_params.copy()
        N_total = gen_params['N']
        train_size = data_params.pop('train_size', 0.8) # вытащил и удалил из словаря
        gen_params['N'] = math.ceil(N_total / 0.8) 

        X_all, Y_all = generate_data(**data_params)

        # Делим
        X_train, X_test, Y_train, Y_test = train_test_split(
            X_all, Y_all, test_size=1.0-train_size, random_state=42
        )

        base_fn, compare_fn, label_name = commands[command]
        data_model = {k: v for k, v in kwargs.items() if k not in data_params}

        # result = (y_pred_train, y_pred_test, w)
        result_base, elapsed_base = run_with_timer(lambda: base_fn(X_train, Y_train, X_test, **data_model), f"BASE ({base_fn.__name__})")
        y_train_base, y_test_base, w_base = result_base

        if compare_fn:
            # result = (y_train_compare, y_test_compare, losses, w)
            result_compare, elapsed_compare = run_with_timer(lambda: compare_fn(X_train, Y_train, X_test, **data_model), label_name) 
            y_train_compare, y_test_compare, losses, w_compare = result_compare
        else:
            y_train_compare, y_test_compare, losses, w_compare = None, None, None, None

        # Метрики для базовой модели (OLS)
        rmse_train_base, r2_train_base = evaluate(Y_train, y_train_base)
        rmse_test_base, r2_test_base = evaluate(Y_test, y_test_base)
        print(f"BASE (OLS)   Train -> RMSE: {rmse_train_base:.4f} | R²: {r2_train_base:.4f}")
        print(f"BASE (OLS)   Test  -> RMSE: {rmse_test_base:.4f} | R²: {r2_test_base:.4f}")

        # Метрики для сравниваемой модели (GD/MBGD)
        if compare_fn and losses is not None:
            rmse_train_compare, r2_train_compare = evaluate(Y_train, y_train_compare)
            rmse_test_compare, r2_test_compare = evaluate(Y_test, y_test_compare)
            
            print(f"{label_name:<11} Train -> RMSE: {rmse_train_compare:.4f} | R²: {r2_train_compare:.4f}")
            print(f"{label_name:<11} Test  -> RMSE: {rmse_test_compare:.4f} | R²: {r2_test_compare:.4f}")
            
            plot_loss(losses, title="График падения ошибки (Loss Curve)")

            if plot_lr:
                alpha = data_model.get("alpha") if data_model.get("alpha") else 0.0
                lr_history = gd_experiment(X_train, Y_train, X_test, compare_fn, alpha)
                plot_lr_experiment(lr_history)

        plot_results(X_test, Y_test, w_base, y_test_base, w_compare, y_test_compare, label_name)


if __name__ == "__main__":
    main()