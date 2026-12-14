import numpy as np
import matplotlib.pyplot as plt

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


x_table = np.array([0., 1., 2., 3.])
y_table = np.array([1., 3., 2., 5.])
y_pert = np.array([1., 3., 2.01, 5.])
x0 = 1.5

print("Коэффициенты многочлена (от старшей степени):", np.round(np.polyfit(x_table, y_table, 3), 6))
p1 = lagrange(x_table, y_table, x0)
p2 = lagrange(x_table, y_pert, x0)
print(f"P(1.5) = {p1:.6f}")
print(f"P(1.5) при y(2) = 2.01: {p2:.6f}")
print(f"изменение результата: {abs(p2 - p1):.6f}, изменение данных: 0.01")
print(f"L_2(1.5) = {lagrange(x_table, [0, 0, 1, 0], x0):.4f}  (коэффициент усиления)")

x_dense = np.linspace(0, 3, 200)
plt.plot(x_dense, [lagrange(x_table, y_table, x) for x in x_dense], 'b-', label='P(x)')
plt.plot(x_dense, [lagrange(x_table, y_pert, x) for x in x_dense], 'r--', label='P(x), y(2) = 2.01')
plt.plot(x_table, y_table, 'ko', label='узлы')
plt.plot(x0, p1, 'gs', label='x = 1.5')
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Многочлен Лагранжа')
plt.show()