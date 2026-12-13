import numpy as np
import matplotlib.pyplot as plt



def linear_interp(x_nodes, y_nodes, x):


    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            t = (x - x_nodes[i]) / (x_nodes[i + 1] - x_nodes[i])
            return y_nodes[i] + t * (y_nodes[i + 1] - y_nodes[i])
    raise ValueError(f"x={x} вне диапазона [{x_nodes[0]}, {x_nodes[-1]}]")


def lagrange(x_nodes, y_nodes, x):

    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * L_i
    return result


# =====================================================================
# Задача 1. e^x по таблице, шаг h = 0.5
# =====================================================================
print("=" * 80)
print("ЗАДАЧА 1. Восстановление значений e^x")
print("=" * 80)

x_table = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
y_table = np.array([1.000, 1.649, 2.718, 4.482, 7.389, 12.182, 20.086])
h = 0.5
x_test = np.array([0.25, 0.75, 1.25, 1.75, 2.25, 2.75])

print(f"{'x':>5} | {'e^x':>9} | {'линейная':>9} | {'ош. лин':>9} | "
      f"{'Лагранж':>9} | {'ош. Лагр':>9} | {'оценка h²M2/8':>13}")
print("-" * 80)
err_lin1, err_lag1 = [], []
for x in x_test:
    true_val = np.exp(x)
    lin = linear_interp(x_table, y_table, x)
    lag = lagrange(x_table, y_table, x)
    err_lin1.append(abs(lin - true_val))
    err_lag1.append(abs(lag - true_val))
    bound = np.exp(x + h / 2) * h**2 / 8     # M2 = e^x на правом конце отрезка
    print(f"{x:>5.2f} | {true_val:>9.4f} | {lin:>9.4f} | {err_lin1[-1]:>9.4f} | "
          f"{lag:>9.4f} | {err_lag1[-1]:>9.4f} | {bound:>13.4f}")

err_lin1, err_lag1 = np.array(err_lin1), np.array(err_lag1)
print(f"\nСредняя ошибка: линейная {err_lin1.mean():.4f}, Лагранж {err_lag1.mean():.4f}")
print(f"Лагранж точнее в среднем в {err_lin1.mean() / err_lag1.mean():.0f} раз")


assert np.allclose([linear_interp(x_table, y_table, x) for x in x_test],
                   np.interp(x_test, x_table, y_table))
print("Сверка линейной с numpy.interp: совпадает")

x_dense = np.linspace(0, 3, 300)
plt.figure(figsize=(9, 5.5))
plt.plot(x_dense, np.exp(x_dense), 'k--', lw=1, label='e^x — истина')
plt.plot(x_dense, [linear_interp(x_table, y_table, x) for x in x_dense],
         'b-', lw=2, label='линейная интерполяция')
plt.plot(x_dense, [lagrange(x_table, y_table, x) for x in x_dense],
         'r-', lw=1.5, label='полином Лагранжа')
plt.plot(x_table, y_table, 'ko', markersize=7, label='узлы таблицы')
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Задача 1: интерполяция e^x (h = 0.5)')
plt.xlabel('x')
plt.ylabel('y')
plt.tight_layout()
plt.savefig('zadacha1.png', dpi=120)


# Задача 2. f(x) = |x| — функция с изломом

print("\n" + "=" * 80)
print("ЗАДАЧА 2. f(x) = |x| на [-2, 2], 9 узлов")
print("=" * 80)

x_table2 = np.array([-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2])
y_table2 = np.abs(x_table2)
x_test2 = np.array([-1.75, -0.75, -0.25, 0.25, 0.75, 1.75])

print(f"{'x':>6} | {'|x|':>6} | {'линейная':>9} | {'ош. лин':>8} | "
      f"{'Лагранж':>9} | {'ош. Лагр':>9}")
print("-" * 60)
for x in x_test2:
    true_val = abs(x)
    lin = linear_interp(x_table2, y_table2, x)
    lag = lagrange(x_table2, y_table2, x)
    print(f"{x:>6.2f} | {true_val:>6.2f} | {lin:>9.4f} | {abs(lin - true_val):>8.4f} | "
          f"{lag:>9.4f} | {abs(lag - true_val):>9.4f}")

x_dense2 = np.linspace(-2, 2, 400)
lag_dense2 = np.array([lagrange(x_table2, y_table2, x) for x in x_dense2])
print(f"\nМаксимальная ошибка Лагранжа на всём отрезке: "
      f"{np.max(np.abs(lag_dense2 - np.abs(x_dense2))):.4f}")

plt.figure(figsize=(9, 5.5))
plt.plot(x_dense2, np.abs(x_dense2), 'k--', lw=1, label='|x| — истина')
plt.plot(x_dense2, [linear_interp(x_table2, y_table2, x) for x in x_dense2],
         'b-', lw=2, label='линейная интерполяция')
plt.plot(x_dense2, lag_dense2, 'r-', lw=1.5, label='полином Лагранжа')
plt.plot(x_table2, y_table2, 'ko', markersize=7, label='узлы таблицы')
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Задача 2: функция с изломом |x|')
plt.xlabel('x')
plt.ylabel('y')
plt.tight_layout()
plt.savefig('zadacha2.png', dpi=120)   
