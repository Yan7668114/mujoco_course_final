import mujoco
import mujoco.viewer
import numpy as np
from numpy.linalg import inv
import time
import os

M = 7.002
l = 0.23
g = 9.81
r = 0.05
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
print("=" * 60)
print("CrazyDog 平衡控制器")
print("=" * 60)
print(f"LQR 增益 K: [{K[0,0]:.4f}, {K[0,1]:.4f}]")
print(f"  - K[0]: {K[0,0]:.4f} (角度增益)")
print(f"  - K[1]: {K[0,1]:.4f} (角速度增益)")
print("=" * 60)

def quat_to_euler(quat):
    w, x, y, z = quat
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = np.copysign(np.pi / 2, sinp)
    else:
        pitch = np.arcsin(sinp)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw

def get_base_state(data):
    pos = data.qpos[0:3]
    quat = data.qpos[3:7]
    vel = data.qvel[0:3]
    ang_vel = data.qvel[3:6]
    roll, pitch, yaw = quat_to_euler(quat)
    pitch_rate = ang_vel[1]
    return pitch, pitch_rate, pos, vel

initial_x = 0.0
position_initialized = False

def balance_controller(model, data):
    global initial_x, position_initialized
    pitch, pitch_rate, pos, vel = get_base_state(data)
    if not position_initialized:
        initial_x = pos[0]
        position_initialized = True
    x_pos = pos[0] - initial_x
    x_vel = vel[0]
    Kp_pos = 0.3
    Kd_pos = 0.2
    target_pitch = -Kp_pos * x_pos - Kd_pos * x_vel
    max_target_pitch = 0.15
    target_pitch = np.clip(target_pitch, -max_target_pitch, max_target_pitch)
    pitch_error = pitch - target_pitch
    state = np.array([[pitch_error], [pitch_rate]])
    tau = -K @ state
    tau_value = float(tau[0, 0])
    tau_max = 12.0
    tau_value = np.clip(tau_value, -tau_max, tau_max)
    
    R_thigh_pos = data.qpos[7]
    R_calf_pos = data.qpos[8]
    L_thigh_pos = data.qpos[10]
    L_calf_pos = data.qpos[11]
    R_thigh_vel = data.qvel[6]
    R_calf_vel = data.qvel[7]
    L_thigh_vel = data.qvel[9]
    L_calf_vel = data.qvel[10]
    
    leg_kp = 150.0
    leg_kd = 15.0
    target_thigh = 0.3
    target_calf = -0.6
    
    R_thigh_torque = leg_kp * (target_thigh - R_thigh_pos) - leg_kd * R_thigh_vel
    R_calf_torque = leg_kp * (target_calf - R_calf_pos) - leg_kd * R_calf_vel
    L_thigh_torque = leg_kp * (target_thigh - L_thigh_pos) - leg_kd * L_thigh_vel
    L_calf_torque = leg_kp * (target_calf - L_calf_pos) - leg_kd * L_calf_vel
    
    leg_tau_max = 12.0
    R_thigh_torque = np.clip(R_thigh_torque, -leg_tau_max, leg_tau_max)
    R_calf_torque = np.clip(R_calf_torque, -leg_tau_max, leg_tau_max)
    L_thigh_torque = np.clip(L_thigh_torque, -leg_tau_max, leg_tau_max)
    L_calf_torque = np.clip(L_calf_torque, -leg_tau_max, leg_tau_max)
    
    data.ctrl[0] = R_thigh_torque
    data.ctrl[1] = R_calf_torque
    data.ctrl[2] = tau_value
    data.ctrl[3] = L_thigh_torque
    data.ctrl[4] = L_calf_torque
    data.ctrl[5] = tau_value
    
    return pitch, pitch_rate, x_pos

def main():
    global position_initialized
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'crazydog_urdf', 'urdf', 'scene.xml')
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    position_initialized = False
    
    print("\n開始平衡控制模擬 (含位置控制)...")
    print("按 ESC 關閉視窗")
    print()
    
    last_print_time = 0
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            pitch, pitch_rate, x_pos = balance_controller(model, data)
            mujoco.mj_step(model, data)
            viewer.sync()
            if data.time - last_print_time >= 1.0:
                print(f"t={data.time:.1f}s, x={x_pos:.3f}m, pitch={np.degrees(pitch):.2f}°")
                last_print_time = data.time
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

if __name__ == "__main__":
    main()
