# ДЗ 9. Метод Ньютона и метод секущих

import math
import matplotlib.pyplot as plt


# ── Функции из лекции ────────────────────────────────────────
def newton(f, df, x0, eps=1e-12, max_iter=100):
    """
    Метод Ньютона (касательных).
    Возвращает: (корень, журнал, статус)
    """
    journal = []
    x = x0
    for k in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if dfx == 0:
            return x, journal, "zero_derivative"
        x_new = x - fx / dfx
        journal.append({
            "iter": k,
            "x": x,
            "f(x)": fx,
            "df(x)": dfx,
            "x_new": x_new,
            "step": abs(x_new - x),
        })
        if abs(x_new - x) < eps or abs(fx) < eps:
            return x_new, journal, "ok"
        x = x_new
    return x, journal, "max_iter"


def secant(f, x0, x1, eps=1e-12, max_iter=100):
    """
    Метод секущих.
    Возвращает: (корень, журнал, статус)
    """
    journal = []
    x_prev, x_curr = x0, x1
    f_prev, f_curr = f(x_prev), f(x_curr)
    for k in range(1, max_iter + 1):
        if f_curr - f_prev == 0:
            return x_curr, journal, "zero_denominator"
        x_new = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        journal.append({
            "iter": k,
            "x_prev": x_prev,
            "x_curr": x_curr,
            "f_curr": f_curr,
            "x_new": x_new,
            "step": abs(x_new - x_curr),
        })
        if abs(x_new - x_curr) < eps or abs(f_curr) < eps:
            return x_new, journal, "ok"
        x_prev, f_prev = x_curr, f_curr
        x_curr = x_new
        f_curr = f(x_curr)
    return x_curr, journal, "max_iter"


def bisection(f, a, b, eps=1e-9, max_iter=200):
    # бисекция из прошлой лекции
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"Нет смены знака на [{a}, {b}]")
    journal = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        length = b - a
        journal.append({"iter": k, "a": a, "b": b, "c": c,
                        "f(c)": fc, "length": length})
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


def print_journal_newton(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'x':>14} | {'f(x)':>14} | {'f`(x)':>14} | {'шаг':>10}")
    print("-" * 70)
    for row in journal:
        print(f"{row['iter']:>3} | {row['x']:>14.10f} | {row['f(x)']:>14.3e} | "
              f"{row['df(x)']:>14.3e} | {row['step']:>10.2e}")


def print_journal_secant(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'x_prev':>14} | {'x_curr':>14} | {'f_curr':>14} | {'шаг':>10}")
    print("-" * 70)
    for row in journal:
        print(f"{row['iter']:>3} | {row['x_prev']:>14.10f} | {row['x_curr']:>14.10f} | "
              f"{row['f_curr']:>14.3e} | {row['step']:>10.2e}")


def print_methods_table(rows):
    print(f"\n{'Метод':<10} | {'Корень':>16} | {'Итераций':>8}")
    print("-" * 42)
    for name, root, n in rows:
        print(f"{name:<10} | {root:>16.12f} | {n:>8}")


# ══════════════════════ Задача 1 ══════════════════════
print("\n########## ЗАДАЧА 1 ##########")

def f1(x):
    return x**3 - 2*x - 5

def df1(x):
    return 3*x**2 - 2

# 1. локализация
print(f"f(2) = {f1(2)},  f(3) = {f1(3)}  → корень на [2, 3]")

# 2. три метода, eps = 1e-10
eps = 1e-10
rb, jb, sb = bisection(f1, 2, 3, eps=eps)
rn, jn, sn = newton(f1, df1, x0=2, eps=eps)
rs, js, ss = secant(f1, x0=2, x1=3, eps=eps)

# 3. журналы
print_journal_newton(jn, "Ньютон: f(x) = x³ − 2x − 5, x₀ = 2")
print_journal_secant(js, "Секущие: f(x) = x³ − 2x − 5, x₀ = 2, x₁ = 3")

# 4. таблица
print_methods_table([
    ("Бисекция", rb, len(jb)),
    ("Секущие", rs, len(js)),
    ("Ньютон", rn, len(jn)),
])

print(f"\nНьютон быстрее бисекции в {len(jb) / len(jn):.1f} раза")
print(f"|Ньютон − бисекция| = {abs(rn - rb):.2e}")
print(f"|Ньютон − секущие|  = {abs(rn - rs):.2e}")


# ══════════════════════ Задача 2 ══════════════════════
print("\n########## ЗАДАЧА 2 ##########")

def f2(x):
    return x**3 - 2*x + 2

def df2(x):
    return 3*x**2 - 2

# 1. график на [-3, 3] + таблица значений
print(" x    | f(x)")
for i in range(13):
    x = -3 + 0.5 * i
    print(f"{x:5.1f} | {f2(x):8.3f}")
# знак меняется только между -2 и -1.5 → корень один

xs = [-3 + i * 0.01 for i in range(601)]
plt.plot(xs, [f2(x) for x in xs])
plt.axhline(0, color="black", linewidth=0.8)
plt.grid()
plt.title("f(x) = x³ − 2x + 2")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.savefig("hw9_task2_plot.png")
plt.close()

# 2. Ньютон с x0 = 0 (ограничим 10 итерациями, чтобы было видно цикл)
r_n0, j_n0, s_n0 = newton(f2, df2, x0=0, eps=1e-10, max_iter=10)
print_journal_newton(j_n0, "Ньютон: f(x) = x³ − 2x + 2, x₀ = 0")
print(f"статус: {s_n0}")

# 3. Ньютон с x0 = -2
r_n2, j_n2, s_n2 = newton(f2, df2, x0=-2, eps=1e-10)
print_journal_newton(j_n2, "Ньютон: x₀ = −2")

# 4. секущие с x0 = -2, x1 = -1
r_s, j_s, s_s = secant(f2, x0=-2, x1=-1, eps=1e-10)
print_journal_secant(j_s, "Секущие: x₀ = −2, x₁ = −1")

# 5. бисекция на [-2, -1]
r_b, j_b, s_b = bisection(f2, -2, -1, eps=1e-10)

# 6. таблица
print(f"\n{'Метод':<10} | {'Старт':>9} | {'Корень':>16} | {'Итераций':>8} | статус")
print("-" * 65)
print(f"{'Ньютон':<10} | {'0':>9} | {r_n0:>16.12f} | {len(j_n0):>8} | {s_n0}")
print(f"{'Ньютон':<10} | {'-2':>9} | {r_n2:>16.12f} | {len(j_n2):>8} | {s_n2}")
print(f"{'Секущие':<10} | {'-2, -1':>9} | {r_s:>16.12f} | {len(j_s):>8} | {s_s}")
print(f"{'Бисекция':<10} | {'[-2, -1]':>9} | {r_b:>16.12f} | {len(j_b):>8} | {s_b}")


# ══════════════════════ Задача 3 ══════════════════════
print("\n########## ЗАДАЧА 3 ##########")

def make_f(k):
    def f(x):
        return math.cos(x) - k * x
    return f

def make_df(k):
    def df(x):
        return -math.sin(x) - k
    return df

# 1. k = 0.5, три метода
f = make_f(0.5)
df = make_df(0.5)
print(f"k = 0.5: f(0) = {f(0):.4f},  f(2) = {f(2):.4f}  → корень на [0, 2]")

rb, jb, _ = bisection(f, 0, 2, eps=1e-10)
rn, jn, _ = newton(f, df, x0=0, eps=1e-10)
rs, js, _ = secant(f, x0=0, x1=2, eps=1e-10)
print_journal_newton(jn, "Ньютон: cos x − 0.5x, x₀ = 0")
print_methods_table([
    ("Бисекция", rb, len(jb)),
    ("Секущие", rs, len(js)),
    ("Ньютон", rn, len(jn)),
])

# 2. разные k, только Ньютон
print(f"\n{'k':>5} | {'Корень':>16} | {'Итераций Ньютона':>16}")
print("-" * 44)
for k in [0.5, 1, 2, 5]:
    r, j, s = newton(make_f(k), make_df(k), x0=0, eps=1e-10)
    print(f"{k:>5} | {r:>16.12f} | {len(j):>16}")

# 3. k = 0.5, разные eps
x_true, _, _ = newton(f, df, x0=0, eps=1e-15)   # эталонный корень
print(f"\nэталонный корень: {x_true:.15f}")
print(f"{'eps':>7} | {'Итераций':>8} | {'последний шаг':>13} | {'Фактическая ошибка':>18}")
print("-" * 58)
for eps in [1e-4, 1e-8, 1e-12]:
    r, j, s = newton(f, df, x0=0, eps=eps)
    print(f"{eps:>7.0e} | {len(j):>8} | {j[-1]['step']:>13.2e} | {abs(r - x_true):>18.3e}")

