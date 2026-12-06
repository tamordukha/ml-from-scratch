import random as r
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.preprocessing import StandardScaler
import math
import time

# lr - Скорость обучения (размер шага)
# epochs - Сколько раз повторим цикл

class LinearRegressionLab:
    def __init__(self, X_data, Y_data):
        self.X_data = X_data
        self.Y_data = Y_data
        self.X_rows = [row[0] for row in X_data]
        self.N = len(Y_data)

        self.X_mean = sum(self.X_rows) / self.N
        self.Y_mean = sum(self.Y_data) / self.N
        self.sigma = math.sqrt(sum((x - self.X_mean) ** 2 for x in self.X_rows) / self.N)

        self.X_flat = [(x - self.X_mean) / self.sigma for x in self.X_rows]


    # --- Вычисляет точность ---
    def evaluate(self, y_true, y_pred):
        if isinstance(y_pred, tuple): # если придет кортеж
            y_pred = y_pred[0]

        n = len(y_true)
        mean_y = sum(y_true) / n

        # 1. MSE и RMSE (на сколько в среднем ошибается линия)
        mse = sum((y_pred[i] - y_true[i]) ** 2 for i in range(n)) / n
        rmse = math.sqrt(mse)

        # 2. R^2 (насколько хорошо линия описывает данные, от 0 до 1)
        ss_res = sum((y_true[i] - y_pred[i]) ** 2 for i in range(n))
        ss_tot = sum((y_true[i] - mean_y) ** 2 for i in range(n))
        # Детерминация показывает насколько сильно поведение Y определяется переменной X. Это доля ошибки, которая осталась у модели по сравнению с арифм. Y
        r2 = 1 - (ss_res / ss_tot)

        return rmse, r2


    # --- Пробует разную длину шагов (lr) ----
    def gd_experiment(self, func, lrs=(0.001, 0.01, 0.1, 1.0), epochs=100):
        results = {}

        for lr in lrs:
            y_pred, losses = func(lr=lr, epochs=epochs)
            results[lr] = losses

        return results

    # --- Обычная регрессия ---
    def lib_ols(self):
        X = np.array(self.X_data)
        y = np.array(self.Y_data)

        model = LinearRegression()
        model.fit(X, y)

        y_pred = model.predict(X)
        return y_pred, None


    # --- Стохастичсекий Градиентный спуск SGD ---
    def lib_sgd(self, lr=0.01, epochs=100):
        X = np.array(self.X_data)
        y = np.array(self.Y_data)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        #sgd_model = SGDRegressor(max_iter=100, eta0=0.01, random_state=42)
        #sgd_model.fit(X_scaled, y)

        # Создаем модель без автоматической остановки, так как управляем эпохами сами
        sgd_model = SGDRegressor(eta0=lr, random_state=42)
        losses = []

        for epoch in range(epochs):
            # partial_fit делает ровно 1 проход (1 эпоху) обучения и не сбрасывает старые веса
            sgd_model.partial_fit(X_scaled, y)
            
            # Каждые 10 эпох замеряем MSE
            if epoch % 10 == 0:
                y_pred_current = sgd_model.predict(X_scaled)
                mse = float(np.mean((y_pred_current - y) ** 2))
                losses.append(mse)

        y_pred_sgd = sgd_model.predict(X_scaled)
        return y_pred_sgd, losses


    # --- Обычная регрессия ---
    def manual_ols(self):
        # Считаем числитель и знаменатель для наклона
        numerator = sum((self.X_rows[i] - self.X_mean) * (self.Y_data[i] - self.Y_mean) for i in range(self.N))
        denominator = sum((self.X_rows[i] - self.X_mean) ** 2 for i in range(self.N))

        k = numerator/denominator
        b = self.Y_mean - k * self.X_mean

        # Обычный y_pred (считается на исходных X от 100 до 150)
        y_pred = [k * x + b for x in self.X_rows]
        return y_pred, None


    # --- Градиентный спуск GD ---
    def manual_gd(self, lr=0.01, epochs=100): # Плохо справляется при маленьком колве эпох
        k = 0.0          # Начальный наклон (наугад)
        b = 0.0          # Начальный сдвиг (наугад)

        losses = [] # История значений ошибки (MSE) для графика

        for epoch in range(epochs):
            # 1. Делаем прогноз текущей линией
            # k * x + b
            y_pred_gd = [k * x + b for x in self.X_flat]
            
            # 2. Считаем ошибку
            # y_pred - y
            error = [y_pred_gd[i] - self.Y_data[i] for i in range(self.N)]
            
            # 3. Вычисляем общие градиенты (суммируем по всем точкам)
            dk = (2 / self.N) * sum(error[i] * self.X_flat[i] for i in range(self.N))
            db = (2 / self.N) * sum(error[i] for i in range(self.N))
            
            # 4. Обновляем параметры (делаем шаг вниз)
            k = k - lr * dk
            b = b - lr * db

            # 5. Записываем значения ошибки
            if epoch % 10 == 0:
                mse = sum((k * self.X_flat[i] + b - self.Y_data[i]) ** 2 for i in range(self.N)) / self.N
                losses.append(mse)

        # 6. Нормированные k и b превращаю в исходные (для исходных Х)
        k_orig = k / self.sigma
        b_orig = b - k * self.X_mean / self.sigma

        y_pred_gd = [k_orig * x + b_orig for x in self.X_rows]
        return y_pred_gd, losses


    '''
    1. Экспоненциальная
    lr *= 0.95 в конце каждой эпохи

    2. Ступенчатая (Step Decay)
    Делить lr пополам (lr *= 0.5) каждые 20–30 эпох (самый популярный)

    3. Обратно пропорциональная (как в sklearn)
    lr = lr_0 / (1 + k * epoch)
    '''

    # --- Стохастичсекий Градиентный спуск SGD (с экспонециальным уменьшением шага lr) ---
    def manual_sgd(self, lr=0.01, epochs=100, decay=0.95):
        k = 0.0          # Начальный наклон (наугад)
        b = 0.0          # Начальный сдвиг (наугад)

        losses = []
        indices = list(range(self.N))

        for epoch in range(epochs):
            r.shuffle(indices)
            for i in indices:
                pred = k * self.X_flat[i] + b
                error = pred - self.Y_data[i]

                dk = 2 * error * self.X_flat[i]
                db = 2 * error

                k = k - lr * dk
                b = b - lr * db

            # Уменьшает шаг на 0.5% в конце каждой эпохи
            lr *= decay

            if epoch % 10 == 0:
                mse = sum((k * self.X_flat[i] + b - self.Y_data[i]) ** 2 for i in range(self.N)) / self.N
                losses.append(mse)

        y_pred_sgd = [k * x + b for x in self.X_flat]
        return y_pred_sgd, losses


    # --- Mini-Batch Градиентный спуск (с экспоненциальным уменьшением шага lr) ---
    def manual_mini_batch_gd(self, lr=0.01, epochs=100, batch_size=32):
        k = 0.0          # Начальный наклон (наугад)
        b = 0.0          # Начальный сдвиг (наугад)

        losses = []
        indices = list(range(self.N))

        for epoch in range(epochs):
            r.shuffle(indices)

            for i in range(0, self.N, batch_size):

                batch_idx = indices[i : i + batch_size]
                current_batch_len = len(batch_idx)

                # 2. Считаем ошибку
                errors = [(k * self.X_flat[idx] + b) - self.Y_data[idx] for idx in batch_idx]

                # 3. Вычисляем средний градиент по этой пачке
                dk = (2 / current_batch_len) * sum(errors[j] * self.X_flat[batch_idx[j]] for j in range(current_batch_len))
                db = (2 / current_batch_len) * sum(errors)

                # 4. Обновляем параметры (делаем шаг вниз)
                k = k - lr * dk
                b = b - lr * db

            lr *= 0.95

            if epoch % 10 == 0:
                mse = sum((k * self.X_flat[i] + b - self.Y_data[i]) ** 2 for i in range(self.N)) / self.N
                losses.append(mse)
        
        y_pred_sgd = [k * x + b for x in self.X_flat]
        return y_pred_sgd, losses


def generate_data():
    r.seed(42)
    X_data = []
    Y_data = []
    for i in range(1000, 1501):
        # Центр в точке i, разброс (sigma) = 100.0 (95% точек попадут в i ± 100)
        random_x = r.gauss(mu=i, sigma=100.0)
        random_y = r.gauss(mu=i, sigma=100.0)

        X_data.append([random_x])
        Y_data.append(random_y)

    return X_data, Y_data


# Засекает время
def run_with_timer(func, name):
    start = time.perf_counter()
    result = func()
    elapsed = time.perf_counter() - start
    print(f"{name} Затраченное время: {elapsed:.6f} сек.")
    return result, elapsed


def plot_results(X_rows, Y_data, y_base, y_compare=None, compare_label=''):
    plt.scatter(X_rows, Y_data, color='blue', s=15, label='Исходные данные')
    plt.plot(X_rows, y_base, color='red', linewidth=2.5, label='Обычная регрессия (OLS)')
    if y_compare is not None and len(y_compare) > 0:
        plt.plot(X_rows, y_compare, color='green', linestyle='--', linewidth=2, label=compare_label)
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.show()


def plot_loss(losses, title="График падения ошибки (Loss Curve)"):
    # Восстанавливаем номера эпох: [0, 10, 20, ...]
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
    plt.yscale('log')          # лог-шкала, иначе дивергенция всё сломает
    plt.xlabel('epoch')
    plt.ylabel('MSE (log scale)')
    plt.legend()
    plt.title('GD: loss vs epoch для разных learning rate')
    plt.show()


def main():
    print("\n====== LINEAR REGRESSION ======")
    print("- lib ols     (exact formula via sklearn)")
    print("- lib sgd     (stochastic GD via sklearn)")
    print("- manual ols  (exact formula from scratch)")
    print("- manual gd   (batch gradient descent)")
    print("- manual sgd  (stochastic gradient descent)")
    print("- manual mbgd (mini-batch gradient descent)")
    print("- exit\n")

    print("\nOptions:")
    print("  --lr, -p, --plot-lr  (add to any GD command to see learning rate experiment)")
    print("  Example: manual gd --lr\n")

    X_data, Y_data = generate_data()
    lab = LinearRegressionLab(X_data, Y_data)

    commands = {
        "lib ols":     (lab.lib_ols,    None, ""),
        "lib sgd":     (lab.lib_ols,    lab.lib_sgd,              "Lib SGD"),
        "manual ols":  (lab.manual_ols, None, ""),
        "manual gd":   (lab.manual_ols, lab.manual_gd,            "Manual GD"),
        "manual sgd":  (lab.manual_ols, lab.manual_sgd,           "Manual SGD"),
        "manual mbgd": (lab.manual_ols, lab.manual_mini_batch_gd, "Manual MBGD")
    }

    while True:

        raw_input = input("\nEnter command: ").strip().lower()

        if raw_input == "exit":
            break

        # Проверяем, есть ли флаг в конце команды
        plot_lr = False
        for flag in ["--lr", "-p", "--plot-lr"]:
            if raw_input.endswith(flag):
                plot_lr = True
                # Отрезаем флаг и лишние пробелы, чтобы получить чистый ключ для словаря
                command = raw_input[:-len(flag)].strip()
                break
        else:
            command = raw_input

        if command not in commands:
            print("Try again.")
            continue

        base_fn, compare_fn, label_name = commands[command]

        result_base, elapsed_base = run_with_timer(base_fn, f"BASE ({base_fn.__name__})")
        y_base, _ = result_base

        if compare_fn:
            result, elapsed_compare = run_with_timer(compare_fn, label_name)
            # result - это кортеж (y_pred, losses)
            y_compare, losses = result
        else:
            y_compare, losses = None, None

        rmse_base, r2_base = lab.evaluate(Y_data, y_base)
        print(f"BASE (OLS)   -> Ошибка (RMSE): {rmse_base:.4f} | Точность (R²): {r2_base:.4f}")

        if y_compare is not None and losses is not None:
            rmse_comp, r2_comp = lab.evaluate(Y_data, y_compare)
            print(f"{label_name:<11} -> Ошибка (RMSE): {rmse_comp:.4f} | Точность (R²): {r2_comp:.4f}")
            plot_loss(losses, title="График падения ошибки (Loss Curve)")

            if plot_lr:
                lr_history = lab.gd_experiment(compare_fn)
                plot_lr_experiment(lr_history)

        plot_results(lab.X_rows, lab.Y_data, y_base, y_compare, label_name)
        

if __name__ == "__main__":
    main()