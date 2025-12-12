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

target_velocity = 0.0
target_turn_rate = 0.0
velocity_step = 0.1
turn_step = 0.3
max_velocity = 1.0
max_turn_rate = 1.5
position_initialized = False
initial_x = 0.0
normal_thigh = 0.3
normal_calf = -0.6

PITCH_DANGER = np.radians(35)
PITCH_FALLEN = np.radians(60)
PITCH_RECOVERED = np.radians(15)
PITCH_STABLE = np.radians(20)
HEIGHT_STANDING = 0.5

ROBOT_STATE_NORMAL = 0
ROBOT_STATE_STABILIZING = 1
ROBOT_STATE_FALLEN_FWD = 2
ROBOT_STATE_FALLEN_BWD = 3
ROBOT_STATE_RECOVERY_1 = 4
ROBOT_STATE_RECOVERY_2 = 5
ROBOT_STATE_RECOVERY_3 = 6
ROBOT_STATE_RECOVERY_4 = 7

robot_state = ROBOT_STATE_NORMAL
phase_start_time = 0.0
recovery_attempt = 0
stabilize_start_time = 0.0

def quat_to_pitch(quat):
    w, x, y, z = quat
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        return np.copysign(np.pi / 2, sinp)
    return np.arcsin(sinp)

def get_base_state(data):
    pos = data.qpos[0:3]
    quat = data.qpos[3:7]
    vel = data.qvel[0:3]
    ang_vel = data.qvel[3:6]
    pitch = quat_to_pitch(quat)
    pitch_rate = ang_vel[1]
    return pitch, pitch_rate, pos, vel

def check_joint_reached(data, target_thigh, target_calf, threshold=0.15):
    R_thigh_pos = data.qpos[7]
    R_calf_pos = data.qpos[8]
    L_thigh_pos = data.qpos[10]
    L_calf_pos = data.qpos[11]
    thigh_ok = abs(R_thigh_pos - target_thigh) < threshold and abs(L_thigh_pos - target_thigh) < threshold
    calf_ok = abs(R_calf_pos - target_calf) < threshold and abs(L_calf_pos - target_calf) < threshold
    return thigh_ok and calf_ok

def apply_leg_control(data, target_thigh, target_calf, leg_kp, leg_kd, wheel_torque):
    R_thigh_pos = data.qpos[7]
    R_calf_pos = data.qpos[8]
    L_thigh_pos = data.qpos[10]
    L_calf_pos = data.qpos[11]
    R_thigh_vel = data.qvel[6]
    R_calf_vel = data.qvel[7]
    L_thigh_vel = data.qvel[9]
    L_calf_vel = data.qvel[10]
    R_thigh_torque = leg_kp * (target_thigh - R_thigh_pos) - leg_kd * R_thigh_vel
    R_calf_torque = leg_kp * (target_calf - R_calf_pos) - leg_kd * R_calf_vel
    L_thigh_torque = leg_kp * (target_thigh - L_thigh_pos) - leg_kd * L_thigh_vel
    L_calf_torque = leg_kp * (target_calf - L_calf_pos) - leg_kd * L_calf_vel
    leg_tau_max = 25.0
    R_thigh_torque = np.clip(R_thigh_torque, -leg_tau_max, leg_tau_max)
    R_calf_torque = np.clip(R_calf_torque, -leg_tau_max, leg_tau_max)
    L_thigh_torque = np.clip(L_thigh_torque, -leg_tau_max, leg_tau_max)
    L_calf_torque = np.clip(L_calf_torque, -leg_tau_max, leg_tau_max)
    wheel_torque = np.clip(wheel_torque, -22.0, 22.0)
    data.ctrl[0] = R_thigh_torque
    data.ctrl[1] = R_calf_torque
    data.ctrl[2] = wheel_torque
    data.ctrl[3] = L_thigh_torque
    data.ctrl[4] = L_calf_torque
    data.ctrl[5] = wheel_torque

def stabilize_controller(data, pitch, pitch_rate):
    target_thigh = 0.8
    target_calf = -1.2
    wheel_torque = -pitch * 80.0 - pitch_rate * 12.0
    wheel_torque = np.clip(wheel_torque, -20.0, 20.0)
    apply_leg_control(data, target_thigh, target_calf, 250.0, 25.0, wheel_torque)

def recovery_phase_1(data, is_backward, current_time):
    global phase_start_time
    target_thigh = 1.4
    target_calf = -2.0
    wheel_torque = 0.0
    apply_leg_control(data, target_thigh, target_calf, 400.0, 35.0, wheel_torque)
    elapsed = current_time - phase_start_time
    joint_reached = check_joint_reached(data, target_thigh, target_calf, 0.25)
    return joint_reached or elapsed > 1.5

def recovery_phase_2(data, is_backward, current_time):
    global phase_start_time
    target_thigh = 0.1
    target_calf = -0.15
    wheel_torque = 20.0 if is_backward else -20.0
    apply_leg_control(data, target_thigh, target_calf, 500.0, 25.0, wheel_torque)
    elapsed = current_time - phase_start_time
    joint_reached = check_joint_reached(data, target_thigh, target_calf, 0.3)
    return joint_reached or elapsed > 1.0

def recovery_phase_3(data, is_backward, current_time):
    global phase_start_time
    target_thigh = 0.4
    target_calf = -0.5
    wheel_torque = 22.0 if is_backward else -22.0
    apply_leg_control(data, target_thigh, target_calf, 200.0, 20.0, wheel_torque)
    elapsed = current_time - phase_start_time
    return elapsed > 0.8

def recovery_phase_4(data, pitch, pitch_rate, current_time):
    global phase_start_time
    height = data.qpos[2]
    elapsed = current_time - phase_start_time
    if height < HEIGHT_STANDING:
        if abs(pitch) < np.radians(30):
            target_thigh = 0.1
            target_calf = -0.1
            wheel_torque = 0.0
            leg_kp = 400.0
            leg_kd = 30.0
            apply_leg_control(data, target_thigh, target_calf, leg_kp, leg_kd, wheel_torque)
        else:
            wheel_torque = -pitch * 80.0 - pitch_rate * 12.0
            wheel_torque = np.clip(wheel_torque, -20.0, 20.0)
            target_thigh = normal_thigh
            target_calf = normal_calf
            apply_leg_control(data, target_thigh, target_calf, 200.0, 20.0, wheel_torque)
    else:
        target_thigh = normal_thigh
        target_calf = normal_calf
        wheel_torque = -pitch * 70.0 - pitch_rate * 10.0
        wheel_torque = np.clip(wheel_torque, -18.0, 18.0)
        apply_leg_control(data, target_thigh, target_calf, 150.0, 15.0, wheel_torque)
    is_stable = (abs(pitch) < PITCH_RECOVERED and 
                 abs(pitch_rate) < np.radians(25) and 
                 height > HEIGHT_STANDING)
    return is_stable, elapsed > 4.0

def velocity_tracking_controller(model, data):
    global initial_x, position_initialized
    pitch, pitch_rate, pos, vel = get_base_state(data)
    ang_vel = data.qvel[3:6]
    yaw_rate = ang_vel[2]
    if not position_initialized:
        initial_x = pos[0]
        position_initialized = True
    x_vel = vel[0]
    vel_error = x_vel - target_velocity
    Kp_vel = 0.5
    target_pitch = -Kp_vel * vel_error
    max_target_pitch = 0.2
    target_pitch = np.clip(target_pitch, -max_target_pitch, max_target_pitch)
    pitch_error = pitch - target_pitch
    state = np.array([[pitch_error], [pitch_rate]])
    tau = -K @ state
    tau_base = float(tau[0, 0])
    tau_max = 12.0
    tau_base = np.clip(tau_base, -tau_max, tau_max)
    Kp_turn = 2.0
    turn_error = target_turn_rate - yaw_rate
    tau_turn = Kp_turn * turn_error
    tau_turn_max = 3.0
    tau_turn = np.clip(tau_turn, -tau_turn_max, tau_turn_max)
    tau_right = tau_base + tau_turn
    tau_left = tau_base - tau_turn
    tau_right = np.clip(tau_right, -tau_max, tau_max)
    tau_left = np.clip(tau_left, -tau_max, tau_max)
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
    R_thigh_torque = leg_kp * (normal_thigh - R_thigh_pos) - leg_kd * R_thigh_vel
    R_calf_torque = leg_kp * (normal_calf - R_calf_pos) - leg_kd * R_calf_vel
    L_thigh_torque = leg_kp * (normal_thigh - L_thigh_pos) - leg_kd * L_thigh_vel
    L_calf_torque = leg_kp * (normal_calf - L_calf_pos) - leg_kd * L_calf_vel
    leg_tau_max = 12.0
    R_thigh_torque = np.clip(R_thigh_torque, -leg_tau_max, leg_tau_max)
    R_calf_torque = np.clip(R_calf_torque, -leg_tau_max, leg_tau_max)
    L_thigh_torque = np.clip(L_thigh_torque, -leg_tau_max, leg_tau_max)
    L_calf_torque = np.clip(L_calf_torque, -leg_tau_max, leg_tau_max)
    data.ctrl[0] = R_thigh_torque
    data.ctrl[1] = R_calf_torque
    data.ctrl[2] = tau_right
    data.ctrl[3] = L_thigh_torque
    data.ctrl[4] = L_calf_torque
    data.ctrl[5] = tau_left
    return pitch, pitch_rate, x_vel, yaw_rate

def main_controller(model, data, current_time):
    global robot_state, phase_start_time, target_velocity, target_turn_rate
    global recovery_attempt, stabilize_start_time
    pitch, pitch_rate, pos, vel = get_base_state(data)
    yaw_rate = data.qvel[5]
    x_vel = vel[0]
    if robot_state == ROBOT_STATE_NORMAL:
        abs_pitch = abs(pitch)
        if abs_pitch > PITCH_DANGER:
            robot_state = ROBOT_STATE_STABILIZING
            stabilize_start_time = current_time
            target_velocity = 0.0
            target_turn_rate = 0.0
            print(f"\n  ⚠️ 即將翻車! 嘗試穩定... (pitch={np.degrees(pitch):.1f}°)")
            return pitch, pitch_rate, x_vel, yaw_rate, "⚠️ 嘗試穩定中", robot_state
        result = velocity_tracking_controller(model, data)
        return result[0], result[1], result[2], result[3], None, robot_state
    elif robot_state == ROBOT_STATE_STABILIZING:
        stabilize_controller(data, pitch, pitch_rate)
        elapsed = current_time - stabilize_start_time
        if abs(pitch) < PITCH_STABLE and abs(pitch_rate) < np.radians(30):
            robot_state = ROBOT_STATE_NORMAL
            print(f"\n  ✅ 穩定成功! 回到正常模式")
            return pitch, pitch_rate, x_vel, yaw_rate, "✅ 穩定成功!", robot_state
        if abs(pitch) > PITCH_FALLEN:
            is_backward = pitch < 0
            robot_state = ROBOT_STATE_FALLEN_BWD if is_backward else ROBOT_STATE_FALLEN_FWD
            phase_start_time = current_time
            recovery_attempt = 0
            direction = "向後" if is_backward else "向前"
            print(f"\n  💥 穩定失敗，翻車了! ({direction})")
            print(f"  🤖 啟動恢復系統...")
            return pitch, pitch_rate, x_vel, yaw_rate, f"💥 翻車! ({direction})", robot_state
        if elapsed > 3.0:
            robot_state = ROBOT_STATE_NORMAL
            print(f"\n  ⏱️ 穩定超時，回到正常模式")
            return pitch, pitch_rate, x_vel, yaw_rate, None, robot_state
        return pitch, pitch_rate, x_vel, yaw_rate, f"⚠️ 穩定中... ({elapsed:.1f}s)", robot_state
    elif robot_state in [ROBOT_STATE_FALLEN_FWD, ROBOT_STATE_FALLEN_BWD]:
        is_backward = (robot_state == ROBOT_STATE_FALLEN_BWD)
        robot_state = ROBOT_STATE_RECOVERY_1
        phase_start_time = current_time
        recovery_attempt += 1
        print(f"\n  🔄 [{recovery_attempt}] 恢復階段 1/4: 收腿蓄力...")
        return pitch, pitch_rate, x_vel, yaw_rate, "🔄 階段1: 收腿蓄力", robot_state
    elif robot_state == ROBOT_STATE_RECOVERY_1:
        is_backward = pitch < 0
        phase_done = recovery_phase_1(data, is_backward, current_time)
        if phase_done:
            robot_state = ROBOT_STATE_RECOVERY_2
            phase_start_time = current_time
            print(f"  🔄 [{recovery_attempt}] 恢復階段 2/4: 腿部蹬出!")
        return pitch, pitch_rate, x_vel, yaw_rate, "🔄 階段1: 收腿蓄力", robot_state
    elif robot_state == ROBOT_STATE_RECOVERY_2:
        is_backward = pitch < 0
        phase_done = recovery_phase_2(data, is_backward, current_time)
        if phase_done:
            robot_state = ROBOT_STATE_RECOVERY_3
            phase_start_time = current_time
            print(f"  🔄 [{recovery_attempt}] 恢復階段 3/4: 輪子加速!")
        return pitch, pitch_rate, x_vel, yaw_rate, "🔄 階段2: 腿部蹬出", robot_state
    elif robot_state == ROBOT_STATE_RECOVERY_3:
        is_backward = pitch < 0
        phase_done = recovery_phase_3(data, is_backward, current_time)
        if phase_done:
            robot_state = ROBOT_STATE_RECOVERY_4
            phase_start_time = current_time
            print(f"  🔄 [{recovery_attempt}] 恢復階段 4/4: 動態平衡...")
        return pitch, pitch_rate, x_vel, yaw_rate, "🔄 階段3: 輪子加速", robot_state
    elif robot_state == ROBOT_STATE_RECOVERY_4:
        is_stable, is_timeout = recovery_phase_4(data, pitch, pitch_rate, current_time)
        if is_stable:
            robot_state = ROBOT_STATE_NORMAL
            recovery_attempt = 0
            print(f"\n  ✅ 恢復成功! 回到正常模式")
            return pitch, pitch_rate, x_vel, yaw_rate, "✅ 恢復成功!", robot_state
        if is_timeout:
            is_backward = pitch < 0
            robot_state = ROBOT_STATE_FALLEN_BWD if is_backward else ROBOT_STATE_FALLEN_FWD
            phase_start_time = current_time
            print(f"\n  🔄 恢復超時，重新嘗試...")
        return pitch, pitch_rate, x_vel, yaw_rate, "🔄 階段4: 動態平衡", robot_state
    return pitch, pitch_rate, x_vel, yaw_rate, None, robot_state

def key_callback(keycode):
    global target_velocity, target_turn_rate
    if robot_state != ROBOT_STATE_NORMAL:
        if keycode in [265, 87, 264, 83, 263, 65, 262, 68]:
            print(f"  ⚠️ 機器人正在恢復中，請稍候...")
            return
    if keycode == 265 or keycode == 87:
        target_velocity += velocity_step
        target_velocity = min(target_velocity, max_velocity)
        print(f"  → 速度: {target_velocity:+.2f} m/s, 轉向: {target_turn_rate:+.2f} rad/s")
    elif keycode == 264 or keycode == 83:
        target_velocity -= velocity_step
        target_velocity = max(target_velocity, -max_velocity)
        print(f"  → 速度: {target_velocity:+.2f} m/s, 轉向: {target_turn_rate:+.2f} rad/s")
    elif keycode == 263 or keycode == 65:
        target_turn_rate += turn_step
        target_turn_rate = min(target_turn_rate, max_turn_rate)
        print(f"  ← 左轉! 速度: {target_velocity:+.2f} m/s, 轉向: {target_turn_rate:+.2f} rad/s")
    elif keycode == 262 or keycode == 68:
        target_turn_rate -= turn_step
        target_turn_rate = max(target_turn_rate, -max_turn_rate)
        print(f"  → 右轉! 速度: {target_velocity:+.2f} m/s, 轉向: {target_turn_rate:+.2f} rad/s")
    elif keycode == 32:
        target_velocity = 0.0
        target_turn_rate = 0.0
        print(f"  ■ 停止!")

def main():
    global position_initialized, target_velocity, target_turn_rate, robot_state
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'crazydog_urdf', 'urdf', 'scene.xml')
    try:
        model = mujoco.MjModel.from_xml_path(model_path)
        data = mujoco.MjData(model)
    except Exception as e:
        print(f"❌ 無法載入模型: {e}")
        return
    mujoco.mj_resetData(model, data)
    position_initialized = False
    target_velocity = 0.0
    target_turn_rate = 0.0
    robot_state = ROBOT_STATE_NORMAL
    print("=" * 65)
    print("  CrazyDog 速度跟隨控制器 (含穩定系統 + 翻車恢復)")
    print("=" * 65)
    print(f"LQR 增益 K: [{K[0,0]:.4f}, {K[0,1]:.4f}]")
    print()
    print("閾值設定:")
    print(f"  ⚠️ 即將翻車: {np.degrees(PITCH_DANGER):.0f}° → 啟動穩定系統")
    print(f"  💥 確定翻車: {np.degrees(PITCH_FALLEN):.0f}° → 啟動恢復系統")
    print("-" * 65)
    print()
    print("控制方式:")
    print("  W / ↑  : 前進    S / ↓  : 後退")
    print("  A / ←  : 左轉    D / →  : 右轉")
    print("  空白鍵 : 停止    ESC : 關閉")
    print()
    print("自動保護系統:")
    print("  ⚠️ 即將翻車 → 強力收腿 + 減速穩定")
    print("  💥 翻車後 → 4階段恢復 (每階段完成後才進行下一階段)")
    print("=" * 65)
    print()
    last_print_time = 0
    robot_state_names = {
        ROBOT_STATE_NORMAL: "正常",
        ROBOT_STATE_STABILIZING: "穩定中",
        ROBOT_STATE_FALLEN_FWD: "前翻",
        ROBOT_STATE_FALLEN_BWD: "後翻",
        ROBOT_STATE_RECOVERY_1: "恢復1",
        ROBOT_STATE_RECOVERY_2: "恢復2",
        ROBOT_STATE_RECOVERY_3: "恢復3",
        ROBOT_STATE_RECOVERY_4: "恢復4"
    }
    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
            while viewer.is_running():
                step_start = time.time()
                current_time = data.time
                pitch, pitch_rate, x_vel, yaw_rate, status_msg, current_state = main_controller(model, data, current_time)
                mujoco.mj_step(model, data)
                viewer.sync()
                if data.time - last_print_time >= 1.0:
                    state_name = robot_state_names.get(current_state, "未知")
                    height = data.qpos[2]
                    if current_state == ROBOT_STATE_NORMAL:
                        print(f"t={data.time:.1f}s | 速度: {x_vel:+.2f}/{target_velocity:+.2f} m/s | 轉向: {yaw_rate:+.2f}/{target_turn_rate:+.2f} rad/s | pitch: {np.degrees(pitch):+.1f}°")
                    else:
                        print(f"t={data.time:.1f}s | [{state_name}] pitch: {np.degrees(pitch):+.1f}° h={height:.2f}m | {status_msg if status_msg else ''}")
                    last_print_time = data.time
                time_until_next_step = model.opt.timestep - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
    except KeyboardInterrupt:
        print("\n程式被使用者中斷")
    except Exception as e:
        print(f"\n❌ 執行錯誤: {e}")

if __name__ == "__main__":
    main()
