# ДЗ 8. Локализация корня и метод половинного деления

import math
import matplotlib.pyplot as plt


# ── Функция бисекции из лекции ───────────────────────────────
def bisection(f, a, b, eps=1e-9, max_iter=200):
    """
    Метод половинного деления с журналом итераций.
    Возвращает: (корень, журнал, статус)
      статус = 'ok'       — достигнута точность по длине интервала
      статус = 'f_zero'   — f(c) == 0 (точное попадание)
      статус = 'max_iter' — исчерпан лимит итераций
    """
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(
            f"Нет смены знака на [{a}, {b}]: f(a)={fa}, f(b)={fb}"
        )

    journal = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        length = b - a

        journal.append({
            "iter": k,
            "a": a,
            "b": b,
            "c": c,
            "f(c)": fc,
            "length": length,
        })

        if fc == 0:
            return c, journal, "f_zero"
        if length < eps:
            return c, journal, "ok"

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    return c, journal, "max_iter"


def print_journal(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'a':>12} | {'b':>12} | {'c':>12} | "
          f"{'f(c)':>14} | {'b-a':>10}")
    print("-" * 80)
    for row in journal:
        print(f"{row['iter']:>3} | {row['a']:>12.8f} | {row['b']:>12.8f} | "
              f"{row['c']:>12.8f} | {row['f(c)']:>14.3e} | "
              f"{row['length']:>10.2e}")


# ══════════════════════ Задача 1 ══════════════════════
print("\n########## ЗАДАЧА 1 ##########")

def f1(x):
    return x**3 - 2*x - 5

# 1. проверка смены знака
print(f"f(2) = {f1(2)},  f(3) = {f1(3)}")
# f(2) = -1 < 0, f(3) = 16 > 0 → корень на [2, 3]

# 2-3. бисекция
root1, j1, s1 = bisection(f1, 2, 3, eps=1e-6)
print_journal(j1, "f(x) = x³ − 2x − 5, [2, 3], eps = 1e-6")
print(f"корень: {root1:.8f},  статус: {s1},  итераций: {len(j1)}")

# 4. проверка
print(f"|f(корень)| = {abs(f1(root1)):.3e}")

# на какой итерации длина впервые < 1e-6
for row in j1:
    if row["length"] < 1e-6:
        print(f"длина интервала впервые < 1e-6 на итерации {row['iter']}")
        break
print(f"теория: log2(1 / 1e-6) = {math.log2(1 / 1e-6):.2f}")


# ══════════════════════ Задача 2 ══════════════════════
print("\n########## ЗАДАЧА 2 ##########")

def f2(x):
    return x**3 - 4*x

# 1. таблица значений с шагом 0.5
print(" x     | f(x)")
for i in range(13):
    x = -3 + 0.5 * i
    print(f"{x:5.1f}  | {f2(x):8.3f}")

# график
xs = [-3 + i * 0.01 for i in range(601)]
plt.plot(xs, [f2(x) for x in xs])
plt.axhline(0, color="black", linewidth=0.8)
plt.grid()
plt.title("f(x) = x³ − 4x")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.savefig("task2_plot.png")
plt.close()

# 2. локализация
# в точках -2, 0, 2 функция равна нулю ровно, поэтому берём интервалы,
# где корень строго внутри, а знаки на концах разные
intervals = [(-3, -1.5), (-1, 0.5), (1.5, 3)]
for a, b in intervals:
    print(f"[{a}, {b}]: f(a) = {f2(a):.3f}, f(b) = {f2(b):.3f}")

# 3-5. бисекция и сравнение с аналитикой: x(x-2)(x+2) = 0
exact = [-2, 0, 2]
print(f"\n{'интервал':>12} | {'корень (числ.)':>15} | {'аналит.':>7} | "
      f"{'|Δ|':>9} | итераций")
print("-" * 65)
for (a, b), xe in zip(intervals, exact):
    r, j, s = bisection(f2, a, b, eps=1e-8)
    print(f"[{a:>4}, {b:>4}] | {r:>15.10f} | {xe:>7} | "
          f"{abs(r - xe):>9.2e} | {len(j)}")

# бисекция на всём [-3, 3]
r, j, s = bisection(f2, -3, 3, eps=1e-8)
print(f"\nна [-3, 3]: корень = {r}, статус: {s}, итераций: {len(j)}")


# ══════════════════════ Задача 3 ══════════════════════
print("\n########## ЗАДАЧА 3 ##########")

def f3(x):
    return math.exp(x) - 3*x

# 1. локализация
print(f"f(0) = {f3(0):.4f},  f(1) = {f3(1):.4f}")

# 2-3. разные eps
eps_list = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
iters = []
print(f"\n{'eps':>7} | {'итераций':>8} | {'log2(1/eps)':>11} | "
      f"{'длина интервала':>15} | {'|f(корень)|':>11}")
print("-" * 65)
for eps in eps_list:
    r, j, s = bisection(f3, 0, 1, eps=eps)
    iters.append(len(j))
    print(f"{eps:>7.0e} | {len(j):>8} | {math.log2(1 / eps):>11.2f} | "
          f"{j[-1]['length']:>15.3e} | {abs(f3(r)):>11.3e}")

# 4. график итераций от eps
plt.plot(eps_list, iters, "o-", label="фактически")
plt.plot(eps_list, [math.log2(1 / e) for e in eps_list], "--", label="log2(1/eps)")
plt.xscale("log")
plt.gca().invert_xaxis()
plt.grid()
plt.legend()
plt.title("Число итераций от eps")
plt.xlabel("eps (лог. шкала)")
plt.ylabel("итерации")
plt.savefig("task3_plot.png")
plt.close()

# 5. прирост итераций
for i in range(len(iters) - 1):
    print(f"{eps_list[i]:.0e} → {eps_list[i+1]:.0e}: +{iters[i+1] - iters[i]} итераций")
print(f"теория: log2(100) = {math.log2(100):.2f}")

