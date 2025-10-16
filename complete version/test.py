import pyzed.sl as sl
import time
import math
from datetime import datetime
import csv
import os
from math import pi

def main():
    # ===== カメラ初期化 =====
    init_params = sl.InitParameters()
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL  # 高精度
    init_params.coordinate_units = sl.UNIT.METER
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    init_params.depth_maximum_distance = 30

    zed = sl.Camera()
    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        print(f"Camera open failed: {repr(status)}")
        exit(1)

    # ===== 位置トラッキング有効化 =====
    tracking_params = sl.PositionalTrackingParameters()
    tracking_params.set_floor_as_origin = True  # ← これで地面に対して水平固定
    tracking_params.set_gravity_as_origin = True  # （オプション）IMU重力方向に基づいて水平補正
    tracking_params.enable_imu_fusion = True  
    status = zed.enable_positional_tracking(tracking_params)
    if status != sl.ERROR_CODE.SUCCESS:
        print(f"Positional tracking enable failed: {repr(status)}")
        zed.close()
        exit(1)

    print("[INFO] SLAM tracking started.")
    print("Press Ctrl+C to stop.")

    # ===== メインループ =====
    pose = sl.Pose()
    try:
        while True:
            if zed.grab() == sl.ERROR_CODE.SUCCESS:
                tracking_state = zed.get_position(pose, sl.REFERENCE_FRAME.WORLD)
                if tracking_state == sl.POSITIONAL_TRACKING_STATE.OK:
                    translation = pose.get_translation(sl.Translation())
                    rotation = pose.get_euler_angles()  # [roll, pitch, yaw] in degrees

                    # 座標取得
                    x, y, z = translation.get()
                    roll, pitch, yaw = rotation*180/pi

                    print(f"x={x:.3f} m, y={y:.3f} m, z={z:.3f} m | yaw={yaw:.2f} , pitch={pitch:.2f}, roll={roll:.2f}")

                time.sleep(0.05)  # 軽い待機（20Hz程度）

    except KeyboardInterrupt:
        print("\n[INFO] Stopping...")
    finally:
        zed.disable_positional_tracking()
        zed.close()
        print("[INFO] SLAM stopped and log saved to")

if __name__ == "__main__":
    main()
