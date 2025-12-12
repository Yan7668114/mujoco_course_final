import numpy as np
from numpy.linalg import inv, eig

M = 7.002
l = 0.23
g = 9.81
J_p = 0.1

nx = 2
nu = 1

A_cont = np.array([
    [0, 1],
    [M * g * l / (J_p + M * l**2), 0]
])

B_cont = np.array([
    [0],
    [-1.0 / (J_p + M * l**2)]
])

delta_t = 0.002
A = np.eye(nx) + delta_t * A_cont
B = delta_t * B_cont

Q = np.diag([100.0, 1.0])
R = np.diag([0.01])

def solve_DARE(A, B, Q, R, maxiter=500, eps=1e-6):
    P = Q.copy()
    for i in range(maxiter):
        Pn = A.T @ P @ A - A.T @ P @ B @ inv(R + B.T @ P @ B) @ B.T @ P @ A + Q
        if (abs(Pn - P)).max() < eps:
            break
        P = Pn
    return Pn

def dlqr(A, B, Q, R):
    P = solve_DARE(A, B, Q, R)
    K = inv(B.T @ P @ B + R) @ (B.T @ P @ A)
    return K

K = dlqr(A, B, Q, R)

A_cl = A - B @ K

eigenvalues = eig(A_cl)[0]

def quat_to_pitch(quat):
    w, x, y, z = quat
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        return np.copysign(np.pi / 2, sinp)
    return np.arcsin(sinp)

def balance_control(theta, theta_dot):
    state = np.array([[theta], [theta_dot]])
    tau = -K @ state
    return float(tau[0, 0])

if __name__ == "__main__":
    print("=" * 60)
    print("CrazyDog LQR 平衡控制系統")
    print("=" * 60)
    
    print("\n【系統參數】")
    print(f"  機器人質量 M = {M} kg")
    print(f"  質心距離 l = {l} m")
    print(f"  轉動慣量 J_p = {J_p} kg·m²")
    print(f"  採樣時間 dt = {delta_t} s ({1/delta_t:.0f} Hz)")
    
    print("\n【連續時間系統矩陣 A_c】")
    print(f"  [[{A_cont[0,0]:8.4f}, {A_cont[0,1]:8.4f}]")
    print(f"   [{A_cont[1,0]:8.4f}, {A_cont[1,1]:8.4f}]]")
    
    print("\n【連續時間輸入矩陣 B_c】")
    print(f"  [[{B_cont[0,0]:8.4f}]")
    print(f"   [{B_cont[1,0]:8.4f}]]")
    
    print("\n【離散時間系統矩陣 A_d】")
    print(f"  [[{A[0,0]:8.4f}, {A[0,1]:8.4f}]")
    print(f"   [{A[1,0]:8.4f}, {A[1,1]:8.4f}]]")
    
    print("\n【離散時間輸入矩陣 B_d】")
    print(f"  [[{B[0,0]:8.4f}]")
    print(f"   [{B[1,0]:8.4f}]]")
    
    print("\n【LQR 成本矩陣】")
    print(f"  Q = diag({Q[0,0]}, {Q[1,1]})")
    print(f"  R = {R[0,0]}")
    
    print("\n【LQR 增益矩陣 K】")
    print(f"  K = [{K[0,0]:.4f}, {K[0,1]:.4f}]")
    
    print("\n【閉環系統矩陣 A_cl】")
    print(f"  [[{A_cl[0,0]:8.4f}, {A_cl[0,1]:8.4f}]")
    print(f"   [{A_cl[1,0]:8.4f}, {A_cl[1,1]:8.4f}]]")
    
    print("\n【閉環極點】")
    for i, ev in enumerate(eigenvalues):
        print(f"  λ{i+1} = {ev.real:.4f} + {ev.imag:.4f}j  |λ| = {abs(ev):.4f}")
    
    stability_margin = 1.0 - max(abs(ev) for ev in eigenvalues)
    print(f"\n【穩定裕度】 {stability_margin:.4f}")
    
    print("\n【控制律】")
    print(f"  τ = {-K[0,0]:.2f}·θ + {-K[0,1]:.2f}·θ̇")
    
    print("\n" + "=" * 60)
