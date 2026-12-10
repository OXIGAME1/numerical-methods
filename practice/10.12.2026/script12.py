import numpy as np
import matplotlib.pyplot as plt

# ── Данные: таблица значений e^x (из условия задачи 1) ─────
x_table = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y_table = np.array([1.0, 2.718, 7.389, 20.086, 54.598])

print("Таблица:")
print("x:", x_table)
print("y:", y_table)


# ── Линейная интерполяция ──────────────────────────────────
def linear_interp(x_nodes, y_nodes, x):
    """
    Кусочно-линейная интерполяция.
    Ищет отрезок [x_i, x_{i+1}], содержащий x, и вычисляет y на прямой.
    """
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            t = (x - x_nodes[i]) / (x_nodes[i + 1] - x_nodes[i])
            return y_nodes[i] + t * (y_nodes[i + 1] - y_nodes[i])
    raise ValueError(f"x={x} вне диапазона [{x_nodes[0]}, {x_nodes[-1]}]")


# ── Полином Лагранжа ───────────────────────────────────────
def lagrange(x_nodes, y_nodes, x):
    """
    Интерполяционный полином Лагранжа.
    Суммирует y_i * L_i(x), где L_i(x) = prod_{j != i} (x - x_j)/(x_i - x_j).
    """
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * L_i
    return result


# ── Восстановление промежуточных значений ──────────────────
x_test = np.array([0.5, 1.5, 2.5, 3.5])
h = x_table[1] - x_table[0]

print("\nВосстановленные значения:")
print(f"{'x':>6} | {'e^x':>10} | {'линейно':>10} | {'ошибка лин':>12} | "
      f"{'Лагранж':>10} | {'ошибка Лагр':>12} | {'оценка h²M2/8':>13}")
print("-" * 92)

err_lin_all = []
err_lag_all = []
for x in x_test:
    true_val = np.exp(x)              # «эталон»
    lin = linear_interp(x_table, y_table, x)
    lag = lagrange(x_table, y_table, x)
    err_lin = abs(lin - true_val)
    err_lag = abs(lag - true_val)
    err_lin_all.append(err_lin)
    err_lag_all.append(err_lag)
    # теоретическая оценка для линейной: M2*h^2/8, M2 = max e^x на отрезке = e^(x_{i+1})
    bound = np.exp(np.ceil(x)) * h**2 / 8
    print(f"{x:>6.2f} | {true_val:>10.4f} | {lin:>10.4f} | {err_lin:>12.4f} | "
          f"{lag:>10.4f} | {err_lag:>12.4f} | {bound:>13.4f}")

err_lin_all = np.array(err_lin_all)
err_lag_all = np.array(err_lag_all)
print("\nЛагранж точнее в", np.round(err_lin_all / err_lag_all, 1), "раз")
print(f"В среднем: в {err_lin_all.mean() / err_lag_all.mean():.1f} раз")


# ── Визуализация ───────────────────────────────────────────
x_dense = np.linspace(x_table[0], x_table[-1], 300)
y_linear = np.array([linear_interp(x_table, y_table, x) for x in x_dense])
y_lagrange = np.array([lagrange(x_table, y_table, x) for x in x_dense])

plt.figure(figsize=(10, 6))
plt.plot(x_dense, np.exp(x_dense), 'k--', lw=1, label='e^x — истина')
plt.plot(x_dense, y_linear, 'b-', lw=2, label='линейная интерполяция')
plt.plot(x_dense, y_lagrange, 'r-', lw=1.5, label='полином Лагранжа')
plt.plot(x_table, y_table, 'ko', markersize=8, label='узлы таблицы')
plt.axhline(0, color='gray', lw=0.5)
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Задача 1: интерполяция e^x по таблице')
plt.xlabel('x')
plt.ylabel('y')
plt.tight_layout()
plt.savefig('task1_lecture.png', dpi=120)
plt.show()