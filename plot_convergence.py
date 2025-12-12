import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import inv, eig

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

M = 7.002
l = 0.23
g = 9.81
J_p = 0.1

nx = 2
nu = 1
delta_t = 0.002

A_cont = np.array([
    [0, 1],
    [M * g * l / (J_p + M * l**2), 0]
])

B_cont = np.array([
    [0],
    [-1.0 / (J_p + M * l**2)]
])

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

P = solve_DARE(A, B, Q, R)
K = inv(B.T @ P @ B + R) @ (B.T @ P @ A)

A_cl = A - B @ K

print("=" * 60)
print("CrazyDog LQR 平衡控制系統分析")
print("=" * 60)
print()

print("【系統參數】")
print(f"  機器人質量 M = {M} kg")
print(f"  質心到輪軸距離 l = {l} m")
print(f"  重力加速度 g = {g} m/s²")
print(f"  機體轉動慣量 J_p = {J_p} kg·m²")
print(f"  採樣時間 dt = {delta_t} s ({1/delta_t:.0f} Hz)")
print()

print("【連續時間系統矩陣 A_c】")
print(f"  {A_cont}")
print()

print("【連續時間輸入矩陣 B_c】")
print(f"  {B_cont.flatten()}")
print()

print("【離散時間系統矩陣 A_d】")
print(f"  {A}")
print()

print("【離散時間輸入矩陣 B_d】")
print(f"  {B.flatten()}")
print()

print("【LQR 成本矩陣】")
print(f"  Q = diag({Q[0,0]}, {Q[1,1]})")
print(f"  R = {R[0,0]}")
print()

print("【LQR 增益矩陣 K】")
print(f"  K = [{K[0,0]:.4f}, {K[0,1]:.4f}]")
print()

print("【閉環系統矩陣 A_cl = A - BK】")
print(f"  {A_cl}")
print()

eigenvalues = eig(A_cl)[0]
print("【閉環極點 (特徵值)】")
for i, ev in enumerate(eigenvalues):
    print(f"  λ{i+1} = {ev.real:.4f} + {ev.imag:.4f}j  |λ| = {abs(ev):.4f}")

stability_margin = 1.0 - max(abs(ev) for ev in eigenvalues)
print(f"\n【穩定裕度】 {stability_margin:.4f} (1 - max|λ|)")
print()

theta_0 = np.radians(15)
theta_dot_0 = 0.0

T = 2.0
N = int(T / delta_t)

time_arr = np.zeros(N)
theta_arr = np.zeros(N)
theta_dot_arr = np.zeros(N)
tau_arr = np.zeros(N)

x = np.array([[theta_0], [theta_dot_0]])

for k in range(N):
    time_arr[k] = k * delta_t
    theta_arr[k] = x[0, 0]
    theta_dot_arr[k] = x[1, 0]
    
    u = -K @ x
    tau_arr[k] = u[0, 0]
    
    tau_arr[k] = np.clip(tau_arr[k], -12.0, 12.0)
    u_clipped = np.array([[tau_arr[k]]])
    
    x = A @ x + B @ u_clipped

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('CrazyDog LQR Balance Control - Convergence Analysis', fontsize=14, fontweight='bold')

ax1 = axes[0, 0]
ax1.plot(time_arr, np.degrees(theta_arr), 'b-', linewidth=2, label='θ (pitch angle)')
ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='Target')
ax1.set_xlabel('Time [s]')
ax1.set_ylabel('Angle [deg]')
ax1.set_title('(a) Pitch Angle Convergence')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_xlim([0, T])

ax2 = axes[0, 1]
ax2.plot(time_arr, np.degrees(theta_dot_arr), 'g-', linewidth=2, label='θ̇ (angular velocity)')
ax2.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='Target')
ax2.set_xlabel('Time [s]')
ax2.set_ylabel('Angular Velocity [deg/s]')
ax2.set_title('(b) Angular Velocity Convergence')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xlim([0, T])

ax3 = axes[1, 0]
ax3.plot(time_arr, tau_arr, 'm-', linewidth=2, label='τ (wheel torque)')
ax3.axhline(y=0, color='r', linestyle='--', alpha=0.5)
ax3.axhline(y=12, color='orange', linestyle=':', alpha=0.5, label='Max torque')
ax3.axhline(y=-12, color='orange', linestyle=':', alpha=0.5)
ax3.set_xlabel('Time [s]')
ax3.set_ylabel('Torque [Nm]')
ax3.set_title('(c) Control Torque')
ax3.legend()
ax3.grid(True, alpha=0.3)
ax3.set_xlim([0, T])

ax4 = axes[1, 1]
ax4.plot(np.degrees(theta_arr), np.degrees(theta_dot_arr), 'b-', linewidth=2)
ax4.plot(np.degrees(theta_arr[0]), np.degrees(theta_dot_arr[0]), 'go', markersize=10, label='Start')
ax4.plot(np.degrees(theta_arr[-1]), np.degrees(theta_dot_arr[-1]), 'ro', markersize=10, label='End')
ax4.set_xlabel('θ [deg]')
ax4.set_ylabel('θ̇ [deg/s]')
ax4.set_title('(d) Phase Portrait')
ax4.legend()
ax4.grid(True, alpha=0.3)
ax4.axis('equal')

plt.tight_layout()
plt.savefig('LQR_convergence_curves.png', dpi=150, bbox_inches='tight')
print("=" * 60)
print("圖表已保存至: LQR_convergence_curves.png")
print("=" * 60)
plt.show()

print("\n【收斂性能指標】")
settle_idx = np.where(np.abs(np.degrees(theta_arr)) < 1.0)[0]
if len(settle_idx) > 0:
    settle_time = time_arr[settle_idx[0]]
    print(f"  穩定時間 (|θ| < 1°): {settle_time:.3f} s")
else:
    print(f"  穩定時間: > {T} s")

print(f"  最大角度: {np.max(np.abs(np.degrees(theta_arr))):.2f}°")
print(f"  最大角速度: {np.max(np.abs(np.degrees(theta_dot_arr))):.2f}°/s")
print(f"  最大控制力矩: {np.max(np.abs(tau_arr)):.2f} Nm")
print(f"  最終角度: {np.degrees(theta_arr[-1]):.4f}°")
print(f"  最終角速度: {np.degrees(theta_dot_arr[-1]):.4f}°/s")
