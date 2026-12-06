"""
bench_ch8.py -- числена симулация към глава 8
„Експериментално определяне на елементите на собствената матрица“.

Дебелата леща от Пример 6.2 (r1 = +60 mm, r2 = -40 mm, d = 10 mm,
n = 1,5) се разглежда като „черна кутия“.  За разстояния на предмета
a_i се „измерват“ разстоянието до образа b_i и напречното увеличение
m_i: точните стойности се пресмятат от собствената матрица и към тях
се добавя случаен шум.  Две прави,

    1/m = C_C a + D_C,        -b/m = A_C a + B_C,

възстановяват собствената матрица (§8.3 и §8.4); условието
det M_C = 1 не се налага и служи за проверка.

Употреба:  python bench_ch8.py
Изисква:   numpy и mathOptics.py в същата папка.
"""
import numpy as np

from mathOptics import system_matrix

# Лещата от Пример 6.2 (mm)
Mc = system_matrix([60.0, -40.0], [10.0], [1.0, 1.5, 1.0])
A, B, C, D = Mc.ravel()


def conjugate(a):
    """Разстояние до образа b и увеличение m за предмет на разстояние a."""
    alpha = C * a + D                  # alpha = 1/m
    b = -(A * a + B) / alpha           # от условието B = 0 за S(b) M_C S(a)
    return b, 1.0 / alpha


def fit_line(x, y, sigma):
    """Претеглена линейна регресия y = p x + q; връща p, q и грешките им."""
    w = 1.0 / sigma ** 2
    S, Sx, Sy = w.sum(), (w * x).sum(), (w * y).sum()
    Sxx, Sxy = (w * x * x).sum(), (w * x * y).sum()
    delta = S * Sxx - Sx ** 2
    p, q = (S * Sxy - Sx * Sy) / delta, (Sxx * Sy - Sx * Sxy) / delta
    return p, q, np.sqrt(S / delta), np.sqrt(Sxx / delta)


def recover(a, b, m, sm, sb):
    """Собствената матрица от измерените a, b, m (грешки sm и sb)."""
    alpha = 1.0 / m
    s_alpha = sm / m ** 2
    beta = -b * alpha
    s_beta = np.abs(beta) * np.sqrt((sb / b) ** 2 + (s_alpha / alpha) ** 2)
    Cc, Dc, sC, sD = fit_line(a, alpha, s_alpha)
    Ac, Bc, sA, sB = fit_line(a, beta, s_beta)
    return np.array([Ac, Bc, Cc, Dc]), np.array([sA, sB, sC, sD])


if __name__ == "__main__":
    print("== Пример 8.1: трите измервания без грешка")
    for a in (80.0, 100.0, 120.0):
        b, m = conjugate(a)
        print("  a = %5.0f mm: m = %.5f, b = %.3f mm" % (a, m, b))

    REL_M, SIG_B, SEED = 0.005, 0.5, 2026
    print("\n== Едно симулирано измерване: a = 60 ... 150 mm, "
          "шум 0,5 %% в m и 0,5 mm в b, seed %d" % SEED)
    a = np.arange(60.0, 151.0, 10.0)
    b0, m0 = conjugate(a)
    rng = np.random.default_rng(SEED)
    m = m0 * (1 + REL_M * rng.standard_normal(a.size))
    b = b0 + SIG_B * rng.standard_normal(a.size)
    est, err = recover(a, b, m, REL_M * np.abs(m), SIG_B)
    names = ["A_C", "B_C (mm)", "C_C (1/mm)", "D_C"]
    true = [A, B, C, D]
    print("  елемент        точно     възстановено +- грешка")
    for nme, t, e, s in zip(names, true, est, err):
        print("  %-11s %10.5f  %10.5f +- %.5f" % (nme, t, e, s))
    det = est[0] * est[3] - est[1] * est[2]
    print("  det = %.4f;  P = %.2f dpt (точно %.2f)"
          % (det, -1e3 * est[2], -1e3 * C))

    N = 20000
    print("\n== Монте Карло, %d повторения" % N)
    rng = np.random.default_rng(SEED + 1)
    ests = np.empty((N, 4))
    for i in range(N):
        mi = m0 * (1 + REL_M * rng.standard_normal(a.size))
        bi = b0 + SIG_B * rng.standard_normal(a.size)
        ests[i], _ = recover(a, bi, mi, REL_M * np.abs(mi), SIG_B)
    dets = ests[:, 0] * ests[:, 3] - ests[:, 1] * ests[:, 2]
    for nme, t, mu, sd in zip(names, true, ests.mean(0), ests.std(0)):
        print("  %-11s точно %10.5f  средно %10.5f  ст. откл. %.5f (%.1f %%)"
              % (nme, t, mu, sd, 100 * sd / abs(t)))
    print("  det: средно %.4f, ст. откл. %.4f" % (dets.mean(), dets.std()))
    print("  P = -C_C: ст. откл. %.2f dpt" % (1e3 * ests[:, 2].std()))
