import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================
# Компьютерная задача 2:
# «Спектральный анализ и ряды Лорана в задачах кибербезопасности»
# Вариант 1
# =============================================================

# -----------------------------
# 0. Данные и результаты первой работы
# -----------------------------
df = pd.read_csv("../variant_01.csv")
t = df["index"].to_numpy(dtype=float)
x = df["traffic"].to_numpy(dtype=float)
N = len(x)

prev = pd.read_csv("../fourier_coefficients_variant_01.csv")
a = prev["a_k"].to_numpy()
b = prev["b_k"].to_numpy()
A = prev["A_k"].to_numpy()
Kmax = len(a) - 1

print(f"Загружено точек: N = {N}")
print(f"Коэффициенты из работы 1: k = 0..{Kmax}")

# Аномальная частота — гармоника с максимальной амплитудой A_k (k >= 1)
k_anom = int(np.argmax(A[1:]) + 1)
mean_A = np.mean(A[1:])
std_A = np.std(A[1:])
print(f"Выбранная частота: k_anom = {k_anom}, A_k = {A[k_anom]:.4f}")
print(f"Порог mean + 3*std из работы 1: {mean_A + 3 * std_A:.4f}")

# =============================================================
# ЧАСТЬ 1. Комплексные коэффициенты и ряд Лорана
# =============================================================

# -----------------------------
# 1. c_k = (a_k - i b_k)/2,  c_-k = (a_k + i b_k)/2,  c_0 = a_0/2
# -----------------------------
c = np.zeros(Kmax + 1, dtype=complex)
c[0] = a[0] / 2.0
for k in range(1, Kmax + 1):
    c[k] = (a[k] - 1j * b[k]) / 2.0

# Проверка: c_k, посчитанные напрямую из ряда, без a_k, b_k
#   c_k = (1/N) * sum T(j) * exp(-i 2 pi k j / N)
c_direct = np.zeros(Kmax + 1, dtype=complex)
for k in range(0, Kmax + 1):
    c_direct[k] = np.sum(x * np.exp(-2j * np.pi * k * t / N)) / N
print(f"\nmax |c_k - c_k(прямой расчёт)| = {np.max(np.abs(c - c_direct)):.2e}")

# -----------------------------
# 2. |c_k| и связь с A_k
# -----------------------------
abs_c = np.abs(c)
ratio = abs_c[1:] / A[1:]
print(f"|c_k| / A_k для k = 1..{Kmax}: min = {ratio.min():.6f}, max = {ratio.max():.6f}")
print(f"|c_0| = {abs_c[0]:.4f} = A_0 = {A[0]:.4f}")

coeff_df = pd.DataFrame({
    "k": np.arange(0, Kmax + 1),
    "Re_c_k": c.real,
    "Im_c_k": c.imag,
    "abs_c_k": abs_c,
    "A_k": A,
    "A_k_div_2": A / 2.0,
})
coeff_df.to_csv("complex_coefficients_variant_01.csv", index=False)
print("Комплексные коэффициенты сохранены в complex_coefficients_variant_01.csv")

print("\nk    Re c_k      Im c_k      |c_k|      A_k/2")
for k in range(0, 6):
    print(f"{k:2d} {c[k].real:10.4f} {c[k].imag:10.4f} {abs_c[k]:10.4f} {A[k] / (1 if k == 0 else 2):10.4f}")
print(f"{k_anom:2d} {c[k_anom].real:10.4f} {c[k_anom].imag:10.4f} {abs_c[k_anom]:10.4f} {A[k_anom] / 2:10.4f}")

plt.figure(figsize=(12, 5))
plt.stem(np.arange(1, Kmax + 1), A[1:] / 2.0, linefmt="C0-", markerfmt="C0o", basefmt=" ", label="A_k / 2")
plt.plot(np.arange(1, Kmax + 1), abs_c[1:], "rx", markersize=8, label="|c_k|")
plt.xlabel("k — номер гармоники")
plt.ylabel("амплитуда")
plt.title("Сравнение |c_k| и A_k/2 (k = 1..50)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("05_ck_vs_Ak.png", dpi=150)
plt.show()

# -----------------------------
# 3. Ряд Лорана: T(t) ≈ sum_{k=-5}^{5} c_k z^k,  z = exp(i w t), w = 2 pi / N
# -----------------------------
K_model = 5
z = np.exp(1j * 2.0 * np.pi * t / N)
T_laurent = np.full(N, c[0], dtype=complex)
for k in range(1, K_model + 1):
    T_laurent += c[k] * z ** k + np.conj(c[k]) * z ** (-k)

print(f"\nmax |Im T_Лоран(t)| = {np.max(np.abs(T_laurent.imag)):.2e}  (сигнал действительный)")
T_laurent = T_laurent.real

# Проверка: совпадает с тригонометрическим многочленом K=5 из работы 1
T_trig = np.full(N, a[0] / 2.0)
for k in range(1, K_model + 1):
    T_trig += a[k] * np.cos(2.0 * np.pi * k * t / N) + b[k] * np.sin(2.0 * np.pi * k * t / N)
print(f"max |T_Лоран - T_триг(K=5)| = {np.max(np.abs(T_laurent - T_trig)):.2e}")

rmse5 = np.sqrt(np.mean((x - T_laurent) ** 2))
print(f"RMSE комплексной модели (K=5): {rmse5:.4f}")

print("\nКомплексная модель трафика (ряд Лорана, K=5):")
print(f"T(z) ≈ {c[0].real:.4f}")
for k in range(1, K_model + 1):
    ck = c[k]
    print(f"  + ({ck.real:.4f} {ck.imag:+.4f}i) z^{k}  + ({ck.real:.4f} {-ck.imag:+.4f}i) z^-{k}")

plt.figure(figsize=(14, 6))
plt.plot(t, x, label="Исходный трафик", linewidth=1.0, alpha=0.8)
plt.plot(t, T_laurent, label=f"Ряд Лорана, K=5 (RMSE={rmse5:.2f})", linewidth=2.0)
plt.xlabel("index")
plt.ylabel("traffic, пакетов/с")
plt.title("Комплексная модель трафика: ряд Лорана с 5 гармониками")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("06_laurent_model.png", dpi=150)
plt.show()

# =============================================================
# ЧАСТЬ 2. Режекторный фильтр H(z) = P(z) / Q(z)
# =============================================================

r = 0.95
theta = 2.0 * np.pi * k_anom / N
z0 = np.exp(1j * theta)   # нуль на единичной окружности
p0 = r * z0               # полюс внутри круга

# H(z) = (z - z0)(z - z0*) / ((z - p0)(z - p0*))
#      = (z^2 - 2cos(theta) z + 1) / (z^2 - 2 r cos(theta) z + r^2)
P = np.array([1.0, -2.0 * np.cos(theta), 1.0])
Q = np.array([1.0, -2.0 * r * np.cos(theta), r ** 2])

# Нормировка: H(1) = 1, чтобы фильтр не менял средний уровень трафика (k = 0).
# Без неё |H(1)| = |1 - z0|^2 / |1 - p0|^2 != 1 и весь ряд сдвигается по уровню.
g = np.polyval(Q, 1.0) / np.polyval(P, 1.0)

zeros = np.roots(P)
poles = np.roots(Q)

print(f"\nmean A_k = {mean_A:.4f}, std A_k = {std_A:.4f}")
print(f"Фильтр: k_anom = {k_anom}, theta = 2*pi*{k_anom}/{N} = {theta:.6f} рад, r = {r}")
print(f"P(z) = z^2 - {2 * np.cos(theta):.6f} z + 1")
print(f"Q(z) = z^2 - {2 * r * np.cos(theta):.6f} z + {r ** 2:.4f}")
print(f"Нормировка g = Q(1)/P(1) = {g:.6f},  H(z) = g * P(z) / Q(z)")
print("Нули  (аналитически):  z0 = {:.6f} {:+.6f}i,  z0* = {:.6f} {:+.6f}i".format(
    z0.real, z0.imag, z0.real, -z0.imag))
print("Полюса (аналитически): p0 = {:.6f} {:+.6f}i,  p0* = {:.6f} {:+.6f}i".format(
    p0.real, p0.imag, p0.real, -p0.imag))
print("Нули  (np.roots):  ", ", ".join(f"{q:.6f}" for q in zeros), " |z| =", np.round(np.abs(zeros), 6))
print("Полюса (np.roots): ", ", ".join(f"{q:.6f}" for q in poles), " |p| =", np.round(np.abs(poles), 6))
stable = np.all(np.abs(poles) < 1.0)
print(f"Все полюса внутри единичного круга: {stable}  =>  фильтр {'устойчив' if stable else 'НЕУСТОЙЧИВ'}")


def H(zz):
    """Передаточная функция режекторного фильтра."""
    return g * (zz - z0) * (zz - np.conj(z0)) / ((zz - p0) * (zz - np.conj(p0)))


# Диаграмма нулей и полюсов: слева вся плоскость, справа крупный план около z0
phi = np.linspace(0, 2 * np.pi, 2000)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 6.5))
for axis in (ax, ax2):
    axis.plot(np.cos(phi), np.sin(phi), "k-", linewidth=1, label="|z| = 1")
    axis.plot(r * np.cos(phi), r * np.sin(phi), "k:", linewidth=0.8, label=f"|z| = r = {r}")
    axis.plot(zeros.real, zeros.imag, "o", markersize=10, markerfacecolor="none",
              markeredgecolor="b", markeredgewidth=2, label="нули z0, z0*")
    axis.plot(poles.real, poles.imag, "rx", markersize=10, markeredgewidth=2, label="полюса p0, p0*")
    axis.axhline(0, color="grey", linewidth=0.5)
    axis.axvline(0, color="grey", linewidth=0.5)
    axis.set_aspect("equal")
    axis.set_xlabel("Re z")
    axis.set_ylabel("Im z")
    axis.grid(True, alpha=0.3)
ax.set_xlim(-1.3, 1.3)
ax.set_ylim(-1.3, 1.3)
ax.set_title(f"Нули и полюса H(z), k_anom = {k_anom}, r = {r}")
ax.legend(loc="lower left")
ax2.set_xlim(z0.real - 0.12, z0.real + 0.12)
ax2.set_ylim(z0.imag - 0.12, z0.imag + 0.12)
ax2.annotate("z0", (z0.real, z0.imag), xytext=(10, 8), textcoords="offset points", color="b")
ax2.annotate("p0 = r z0", (p0.real, p0.imag), xytext=(-70, -18), textcoords="offset points", color="r")
ax2.set_title("Крупный план около z0")
plt.tight_layout()
plt.savefig("07_pole_zero.png", dpi=150)
plt.show()

# =============================================================
# ДОПОЛНИТЕЛЬНАЯ ЧАСТЬ. Наложение фильтра на трафик
# =============================================================

# -----------------------------
# 1. H(z) во всех точках z_k = exp(i 2 pi k / N), k = 0..N-1
# -----------------------------
k_all = np.arange(N)
z_k = np.exp(1j * 2.0 * np.pi * k_all / N)
H_k = H(z_k)
print(f"\n|H| на k = {k_anom}: {abs(H_k[k_anom]):.2e},  на k = {N - k_anom}: {abs(H_k[N - k_anom]):.2e}")
print(f"|H| на k = 0: {abs(H_k[0]):.6f},  на k = {k_anom - 3}: {abs(H_k[k_anom - 3]):.4f},  "
      f"на k = {k_anom + 3}: {abs(H_k[k_anom + 3]):.4f}")

# -----------------------------
# 2. X[z_k] = sum_n x[n] z_k^{-n}  (Z-преобразование на единичной окружности = ДПФ, вручную, без FFT)
# -----------------------------
n_all = np.arange(N)
W = np.exp(-2j * np.pi * np.outer(k_all, n_all) / N)   # W[k, n] = z_k^{-n}
X = W @ x
Y = H_k * X

# -----------------------------
# 3. Обратное преобразование: y[n] = (1/N) sum_k Y[z_k] exp(i 2 pi k n / N), берём Re
# -----------------------------
W_inv = np.exp(2j * np.pi * np.outer(n_all, k_all) / N)
y_c = (W_inv @ Y) / N
print(f"max |Im y[n]| = {np.max(np.abs(y_c.imag)):.2e}")
y = y_c.real

# Проверка корректности обратного ДПФ на исходном сигнале
x_back = ((W_inv @ X) / N).real
print(f"max |x - IDFT(DFT(x))| = {np.max(np.abs(x - x_back)):.2e}")

# Спектр отфильтрованного сигнала тем же способом, что и в работе 1
A_y = np.zeros(Kmax + 1)
A_y[0] = abs(np.mean(y))
for k in range(1, Kmax + 1):
    ak = (2.0 / N) * np.sum(y * np.cos(2.0 * np.pi * k * t / N))
    bk = (2.0 / N) * np.sum(y * np.sin(2.0 * np.pi * k * t / N))
    A_y[k] = np.sqrt(ak ** 2 + bk ** 2)

print(f"\nA_{k_anom}: до фильтра = {A[k_anom]:.4f}, после = {A_y[k_anom]:.2e}")
print(f"Средний уровень: до = {A[0]:.4f}, после = {A_y[0]:.4f}")
print(f"RMSE(x - y) = {np.sqrt(np.mean((x - y) ** 2)):.4f}")

top_idx = np.argsort(A_y[1:])[::-1][:5] + 1
print("Топ-5 гармоник после фильтра:", ", ".join(f"k={k} ({A_y[k]:.4f})" for k in top_idx))

pd.DataFrame({"index": t.astype(int), "traffic": x, "filtered": y}).to_csv(
    "filtered_traffic_variant_01.csv", index=False)

# АЧХ фильтра
w = np.linspace(0, np.pi, 4000)
plt.figure(figsize=(12, 5))
plt.plot(w * N / (2 * np.pi), np.abs(H(np.exp(1j * w))), linewidth=1.2)
plt.axvline(k_anom, color="r", linestyle="--", linewidth=1, label=f"k_anom = {k_anom}")
plt.xlim(0, 60)
plt.xlabel("k (частота в единицах 2π/N)")
plt.ylabel("|H(e^{iω})|")
plt.title(f"АЧХ режекторного фильтра, r = {r}")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("08_frequency_response.png", dpi=150)
plt.show()

# Исходный и отфильтрованный трафик + удалённая компонента x - y
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                               gridspec_kw={"height_ratios": [2, 1]})
ax1.plot(t, x, label="Исходный трафик", linewidth=1.0, alpha=0.8)
ax1.plot(t, y, label=f"После фильтра (k = {k_anom} подавлена)", linewidth=1.0, alpha=0.9)
ax1.set_ylabel("traffic, пакетов/с")
ax1.set_title("Исходный и отфильтрованный трафик")
ax1.legend()
ax1.grid(True, alpha=0.3)
ax2.plot(t, x - y, color="C3", linewidth=1.0)
ax2.set_xlabel("index")
ax2.set_ylabel("x - y")
ax2.set_title(f"Удалённая фильтром компонента (≈ гармоника k = {k_anom} и соседние)")
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("09_filtered_traffic.png", dpi=150)
plt.show()

# Спектр до и после
plt.figure(figsize=(12, 5))
kk = np.arange(1, Kmax + 1)
plt.bar(kk - 0.2, A[1:], width=0.4, label="до фильтра")
plt.bar(kk + 0.2, A_y[1:], width=0.4, label="после фильтра")
plt.axvline(k_anom, color="r", linestyle="--", linewidth=1)
plt.xlabel("k — номер гармоники")
plt.ylabel("A_k — амплитуда")
plt.title(f"Спектр A_k до и после фильтрации (k = {k_anom} подавлена)")
plt.legend()
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("10_filtered_spectrum.png", dpi=150)
plt.show()

print("\nГотово. Графики и CSV сохранены в текущей папке.")
