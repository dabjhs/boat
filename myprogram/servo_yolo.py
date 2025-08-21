# 0806 yoloで2物体検出時に変更
# 0807 targetの絶対座標を保存しておくコードを追記
import ogl_viewer.tracking_viewer as gl
import pyzed.sl as sl
import argparse
import time 
import argparse
import cv2
import numpy as np
import cv_viewer.tracking_viewer as cv_viewer

# ===== サーボ制御設定 =====
SERIAL_PORT = '/dev/serial/by-id/usb-Arduino__www.arduino.cc__0043_8523533303535131C2B1-if00'
BAUD_RATE = 115200
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)

# ===== カメラ設定 =====
CAMERA_WIDTH = 1280
FRAME_CENTER_X = CAMERA_WIDTH // 2
SERVO_CENTER_ANGLE = 90
SERVO_LIMIT_MIN = 30
SERVO_LIMIT_MAX = 150

# ===== PIDゲイン設定 =====
KP = 0.00005   # 比例ゲイン
KI = 0.005 # 積分ゲイン
KD = 0.00008   # 微分ゲイン

def main():
    # ----- ZED初期化 -----
    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD720
    init_params.depth_mode = sl.DEPTH_MODE.PERFORMANCE
    init_params.coordinate_units = sl.UNIT.METER

    # ZEDカメラオープン
    if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
        print("ZEDを開けませんでした")
        exit(1)

    # ----- Positional Trackingを有効化 -----
    positional_tracking_parameters = sl.PositionalTrackingParameters()
    err = zed.enable_positional_tracking(positional_tracking_parameters)
    if err != sl.ERROR_CODE.SUCCESS:
        print("Positional Trackingを有効化できません")
        exit(1)

    # ----- オブジェクト検出設定 -----
    obj_param = sl.ObjectDetectionParameters()
    obj_param.detection_model = sl.OBJECT_DETECTION_MODEL.CUSTOM_YOLOLIKE_BOX_OBJECTS
    obj_param.custom_onnx_file = "cone.onnx"
    obj_param.enable_tracking = True
    obj_param.enable_segmentation = False

    err = zed.enable_object_detection(obj_param)
    if err != sl.ERROR_CODE.SUCCESS:
        print("オブジェクト検出を有効化できません")
        exit(1)

    obj_runtime_param = sl.ObjectDetectionRuntimeParameters()
    obj_runtime_param.detection_confidence_threshold = 80

    objects = sl.Objects()
    runtime = sl.RuntimeParameters()

    # サーボ初期位置
    current_angle = SERVO_CENTER_ANGLE
    ser.write(f"{current_angle}\n".encode())

    # PID用変数
    prev_error = 0
    integral = 0
    prev_time = time.time()

    while True:
        if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            image = sl.Mat()
            zed.retrieve_image(image, sl.VIEW.LEFT)
            frame = image.get_data()

            # オブジェクト検出
            zed.retrieve_objects(objects, obj_runtime_param)
            obj_list = objects.object_list

            if len(obj_list) > 0:
                obj = obj_list[0]
                bbox = obj.bounding_box_2d

                if bbox is not None and len(bbox) >= 4:
                    center_x = int((bbox[0][0] + bbox[2][0]) / 2)

                    # --- PID制御 ---
                    error = FRAME_CENTER_X - center_x
                    current_time = time.time()
                    dt = current_time - prev_time if prev_time is not None else 0.01

                    # 誤差が小さいときは積分を止める
                    if abs(error) > 5:  
                        integral += error * dt
                    else:
                        integral = 0  # 誤差小ならリセット

                    # 積分項に上限設定（アンチワインドアップ）
                    integral = max(-500, min(500, integral))

                    # PID計算
                    derivative = (error - prev_error) / dt if dt > 0 else 0
                    control = KP * error + KI * integral + KD * derivative

                    # サーボ角度更新
                    current_angle += control
                    current_angle = max(SERVO_LIMIT_MIN, min(SERVO_LIMIT_MAX, int(current_angle)))

                    # Arduinoへ送信
                    current_angle = max(0, min(180, current_angle))
                    ser.write(f"{current_angle}\n".encode())

                    prev_error = error
                    prev_time = current_time

                    # バウンディングボックス描画
                    pt1 = (int(bbox[0][0]), int(bbox[0][1]))
                    pt2 = (int(bbox[2][0]), int(bbox[2][1]))
                    color = (0, 255, 0) if obj.tracking_state == sl.OBJECT_TRACKING_STATE.OK else (0, 0, 255)
                    cv2.rectangle(frame, pt1, pt2, color, 2)

                    x, y, z = obj.position
                    distance = (x**2 + y**2 + z**2)**0.5
                    label = obj.label
                    tracking_state = obj.tracking_state
                    info_text = f"{label} {tracking_state} {distance:.2f}m"
                    cv2.putText(frame, info_text, (pt1[0], pt1[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            cv2.imshow("YOLO+ZED Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # 終了処理
    zed.disable_object_detection()
    zed.disable_positional_tracking()
    zed.close()
    ser.close()

if __name__ == "__main__":
    main()



