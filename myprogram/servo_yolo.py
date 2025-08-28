# 0806 yoloで2物体検出時に変更
# 0807 targetの絶対座標を保存しておくコードを追記
# サーボモーター実装完了
# スラスターのpid制御を開始、これはslamとサーボモーターの動作検証用のためsend_udp関数内の送信コードはコメントアウトしている
import ogl_viewer.tracking_viewer as gl
import pyzed.sl as sl
import argparse
import time 
import argparse
import cv2
import numpy as np
import cv_viewer.tracking_viewer as cv_viewer
import serial
import csv
from datetime import datetime
import math
import socket

#-----スラスター制御用pidクラス-----
# pid ver1
class PIDController:
    def __init__(self, Kp, Ki, Kd):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.integral = 0
        self.prev_error = 0

    def update(self, error, dt):
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt if dt > 0 else 0
        self.prev_error = error
        return self.Kp * error + self.Ki * self.integral + self.Kd * derivative


# 推力
def compute_thrust(d_err, speed, dt, pid, prev_d_err,
                   slowdown_range=1.0, brake_force=-20, max_output=40):
    thrust = pid.update(d_err, dt)

    if abs(d_err) < slowdown_range:
        thrust *= max(0.1, 1.0 - abs(d_err) / slowdown_range)

    if prev_d_err * d_err < 0:
        thrust = brake_force

    thrust = max(min(thrust, max_output), -max_output)
    return thrust

def send_udp(thrust, ip='192.168.0.200', port=8888):
    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)  # ブロードキャスト有効化
    try:
        message = f"$CO1,{int(thrust)},{int(thrust)},0,0,*"
        # udp_socket.sendto(message.encode('utf-8'), (ip, port)) # 送信しないことにした。動作検証用のため
        print(f"Message '{message}' sent to {ip}:{port}")
        print("message")
    except Exception as e:
        print(f"Error sending message: {e}")
    finally:
        udp_socket.close()
#-----ここまで-----

# ===== サーボ制御設定 =====
SERIAL_PORT = '/dev/serial/by-id/usb-Arduino__www.arduino.cc__0043_8523533303535131C2B1-if00'
BAUD_RATE = 115200
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)

# ===== カメラ設定 =====
CAMERA_WIDTH = 1280
FRAME_CENTER_X = CAMERA_WIDTH // 2
SERVO_CENTER_ANGLE = 90
SERVO_LIMIT_MIN = 0
SERVO_LIMIT_MAX = 180

# ===== PIDゲイン設定 ===== サーボモーター用
KP = 0.005   # 比例ゲイン
KI = 0.005 # 積分ゲイン
KD = 0.00008   # 微分ゲイン

def parse_args(init, opt):
    if len(opt.input_svo_file) > 0 and opt.input_svo_file.endswith(".svo"):
        init.set_from_svo_file(opt.input_svo_file)
        print("[Sample] Using SVO File input: {0}".format(opt.input_svo_file))
    elif len(opt.ip_address) > 0 :
        ip_str = opt.ip_address
        if ip_str.replace(':','').replace('.','').isdigit() and len(ip_str.split('.'))==4 and len(ip_str.split(':'))==2:
            init.set_from_stream(ip_str.split(':')[0],int(ip_str.split(':')[1]))
            print("[Sample] Using Stream input, IP : ",ip_str)
        elif ip_str.replace(':','').replace('.','').isdigit() and len(ip_str.split('.'))==4:
            init.set_from_stream(ip_str)
            print("[Sample] Using Stream input, IP : ",ip_str)
        else :
            print("Unvalid IP format. Using live stream")
    if ("resolution" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.HD2K
        print("[Sample] Using Camera in resolution HD2K")
    elif ("HD1200" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.HD1200
        print("[Sample] Using Camera in resolution HD1200")
    elif ("HD1080" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.HD1080
        print("[Sample] Using Camera in resolution HD1080")
    elif ("HD720" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.HD720
        print("[Sample] Using Camera in resolution HD720")
    elif ("SVGA" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.SVGA
        print("[Sample] Using Camera in resolution SVGA")
    elif ("VGA" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.VGA
        print("[Sample] Using Camera in resolution VGA")
    elif len(opt.resolution)>0: 
        print("[Sample] No valid resolution entered. Using default")
    else : 
        print("[Sample] Using default resolution")

def main(opt: argparse.Namespace):
    quit = False

    print("Initializing Camera...")

    input_type = sl.InputType()
    if opt.svo is not None:
        input_type.set_from_svo_file(opt.svo)

    # Create a InitParameters object and set configuration parameters
    init_params = sl.InitParameters(input_t=input_type, svo_real_time_mode=True)
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    init_params.depth_maximum_distance = 50
    is_playback = opt.svo is not None and len(opt.svo) > 0 # Defines if an SVO is used
    init_params.coordinate_units = sl.UNIT.METER
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    
    parse_args(init_params, opt)

    zed = sl.Camera()
    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        print("Camera Open", status, "Exit program.")
        exit(1)

    if len(opt.roi_mask_file) > 0:
        mask_roi = sl.Mat()
        err = mask_roi.read(opt.roi_mask_file)
        if err == sl.ERROR_CODE.SUCCESS:
            zed.set_region_of_interest(mask_roi, [sl.MODULE.ALL])
        else:
            print(f"Error loading Region of Interest file {opt.roi_mask_file}. Please check the path.")
    camera_configuration = zed.get_camera_information().camera_configuration
    print("Initializing Camera... DONE")


    tracking_params = sl.PositionalTrackingParameters() #set parameters for Positional Tracking
    tracking_params.enable_imu_fusion = True
    tracking_params.mode = sl.POSITIONAL_TRACKING_MODE.GEN_1
    status = zed.enable_positional_tracking(tracking_params) #enable Positional Tracking
    if status != sl.ERROR_CODE.SUCCESS:
        print("[Sample] Enable Positional Tracking : "+repr(status)+". Exit program.")
        zed.close()
        exit()
    print("Enabling Positional Tracking... DONE")

    # Enable object detection module
    print("Enabling Object Detection...")
    obj_param = sl.ObjectDetectionParameters()
    obj_param.detection_model = sl.OBJECT_DETECTION_MODEL.CUSTOM_YOLOLIKE_BOX_OBJECTS
    obj_param.custom_onnx_file = opt.custom_onnx
    obj_param.enable_tracking = True
    obj_param.enable_segmentation = False  # designed to give person pixel mask using Stereolabs internal models
    status = zed.enable_object_detection(obj_param)
    if status != sl.ERROR_CODE.SUCCESS:
        print(f"Object Detection enable : {repr(status)}. Exit program.")
        zed.close()
        exit()
    print("Enabling Object Detection... DONE")

    # Setting custom OD runtime parameters
    detection_parameters_rt = sl.CustomObjectDetectionRuntimeParameters()
    # Default properties, apply to all object class
    detection_parameters_rt.object_detection_properties.detection_confidence_threshold = 30
    # Specific properties, override the default properties
    props_dict = {
        1: sl.CustomObjectDetectionProperties(),
        2: sl.CustomObjectDetectionProperties()
    }
    props_dict[1].native_mapped_class = sl.OBJECT_SUBCLASS.PERSON
    props_dict[1].object_acceleration_preset = sl.OBJECT_ACCELERATION_PRESET.MEDIUM
    props_dict[1].detection_confidence_threshold = 40
    props_dict[2].detection_confidence_threshold = 50
    props_dict[2].max_allowed_acceleration = 10 * 10
    detection_parameters_rt.object_class_detection_properties = props_dict


    image_aspect_ratio = camera_configuration.resolution.width/camera_configuration.resolution.height
    requested_low_res_w = min(1280, camera_configuration.resolution.width)

    display_resolution = sl.Resolution(requested_low_res_w, requested_low_res_w/image_aspect_ratio)
    image_scale = [display_resolution.width / camera_configuration.resolution.width,
                    display_resolution.height / camera_configuration.resolution.height]
    image_left_ocv = np.full((display_resolution.height, display_resolution.width, 4), [245, 239, 239,255], np.uint8)

    # Utilities for tracks view
    camera_config = zed.get_camera_information().camera_configuration
    tracks_resolution = sl.Resolution(400, display_resolution.height)
    track_view_generator = cv_viewer.TrackingViewer(tracks_resolution, camera_config.fps, init_params.depth_maximum_distance*1000, 2)
    track_view_generator.set_camera_calibration(camera_config.calibration_parameters)
    image_track_ocv = np.zeros((tracks_resolution.height, tracks_resolution.width, 4), np.uint8)

    # Will store the 2D image and tracklet views 
    global_image = np.full((display_resolution.height, display_resolution.width+tracks_resolution.width, 4), [245, 239, 239,255], np.uint8)
    pc_resolution = sl.Resolution(requested_low_res_w, requested_low_res_w / image_aspect_ratio) 
    point_cloud = sl.Mat(pc_resolution.width, pc_resolution.height, sl.MAT_TYPE.F32_C4, sl.MEM.CPU)
    objects = sl.Objects()
    image_left = sl.Mat()
    cam_w_pose = sl.Pose()
    image_scale = (display_resolution.width/camera_config.resolution.width,display_resolution.height/camera_config.resolution.height)


    runtime = sl.RuntimeParameters()
    # camera_pose = sl.Pose()

    # If there is a part of the image containing a static zone, the tracking accuracy will be significantly impacted
    # The region of interest auto detection is a feature that can be used to remove such zone by masking the irrelevant area of the image.
    # The region of interest can be loaded from a file :
    roi = sl.Mat()
    roi_name = "roi_mask.png"
    #roi.read(roi_name)
    #zed.set_region_of_interest(roi, [sl.MODULE.POSITIONAL_TRACKING])
    # or alternatively auto detected at runtime:
    roi_param = sl.RegionOfInterestParameters()

    # If the region of interest is not loaded from a file, the auto detection can be enabled
    # if opt.roi_mask_file == "":
    #     roi_param.auto_apply_module = {sl.MODULE.DEPTH, sl.MODULE.POSITIONAL_TRACKING}
    #     zed.start_region_of_interest_auto_detection(roi_param)
    #     print("[Sample]  Region Of Interest auto detection is running.")

    camera_info = zed.get_camera_information()
    # Create OpenGL viewer
    viewer = gl.GLViewer()
    viewer.init(camera_info.camera_model)
    py_translation = sl.Translation()
    pose_data = sl.Transform()

    text_translation = ""
    text_rotation = ""

    roi_state = sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.NOT_ENABLED


    objects = sl.Objects() 
    runtime_parameters = sl.RuntimeParameters()
    runtime_parameters.confidence_threshold = 50

    # デバッグ用----
    err = zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA, sl.MEM.CPU, pc_resolution)
    if err != sl.ERROR_CODE.SUCCESS:
        print("[ERROR] retrieve_measure failed:", err)

    print("PC resolution:", pc_resolution.width, pc_resolution.height)

    
    #----サーボモーター関連
    # サーボ初期位置
    current_angle = SERVO_CENTER_ANGLE
    ser.write(f"{current_angle}\n".encode())
    # PID用変数
    prev_error = 0
    integral = 0
    prev_time = time.time()
    #----ここまでサーボモーター関連


    # スラスターのPID関連----
    pid = PIDController(Kp=20, Ki=0.0, Kd=10)
    prev_d_err = 0.0
    last_time = time.time()
    e_dist = 5 # 偏差eを一旦この数値で初期化、検出したら数値は更新される
    #-----

    # ログファイルの初期化-----
    now_str = datetime.now().strftime("%Y-%m-%d_%H%M")
    log_filename = f"thrust_log_{now_str}.csv"
    log_file = open(log_filename, mode='w', newline='')
    csv_writer = csv.writer(log_file)
    csv_writer.writerow(["timestamp", "distance_dist[m]", "velocity[m/s]", "thrust"])
    # ここまでスラスターのPID関連----


    while viewer.is_available():
        viewer.extra_markers = []
        status = zed.retrieve_custom_objects(objects, detection_parameters_rt)

        if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS and status == sl.ERROR_CODE.SUCCESS:
            tracking_state = zed.get_position(cam_w_pose,sl.REFERENCE_FRAME.WORLD) #Get the position of the camera in a fixed reference frame (the World Frame)
            tracking_status = zed.get_positional_tracking_status()

            #Get rotation and translation and displays it
            if tracking_state == sl.POSITIONAL_TRACKING_STATE.OK:
                rotation = cam_w_pose.get_rotation_vector()
                translation = cam_w_pose.get_translation(py_translation)
                text_rotation = str((round(rotation[0], 2), round(rotation[1], 2), round(rotation[2], 2)))
                text_translation = str((round(translation.get()[0], 2), round(translation.get()[1], 2), round(translation.get()[2], 2)))

            pose_data = cam_w_pose.pose_data(sl.Transform())
            # Update rotation, translation and tracking state values in the OpenGL window
            viewer.updateData(pose_data, text_translation, text_rotation, tracking_status)

            # If the region of interest auto detection is running, the resulting mask can be saved and reloaded for later use
            if opt.roi_mask_file == "" and roi_state == sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.RUNNING and zed.get_region_of_interest_auto_detection_status() == sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.READY:
                print("Region Of Interest detection done! Saving into {}".format(roi_name))
                zed.get_region_of_interest(roi, sl.Resolution(0,0), sl.MODULE.POSITIONAL_TRACKING)
                roi.write(roi_name)

            roi_state = zed.get_region_of_interest_auto_detection_status()
            
            # 描画対象の物体の相対座標（zedyoloによる座標）、opnegl_viewer用のマーカーを追加
            positions = [obj.position for obj in objects.object_list]

            for pos in positions:
                viewer.add_marker(pos)
            
            # 物体検出の描画---
            zed.retrieve_image(image_left, sl.VIEW.LEFT, sl.MEM.CPU)
            image_ocv = image_left.get_data()
            image_ocv = cv2.cvtColor(image_ocv, cv2.COLOR_RGBA2RGB) 

            for obj in objects.object_list:
                label = str(obj.label)
                tracking_state = str(obj.tracking_state)

                # --- 検出された物体が2個のとき # 偏差eの計算および、目標物体の絶対座標保存
                # カメラの現在位置を取得
                cam_tx, cam_ty, cam_tz = translation.get()

                if len(objects.object_list) == 2:
                    # X座標で左→右の順に並べる（相対座標のxを使用）
                    objs_sorted = sorted(objects.object_list, key=lambda obj: obj.position[0])

                    target1_rel = objs_sorted[0].position  # 相対座標
                    target2_rel = objs_sorted[1].position

                    # 絶対座標（カメラの現在位置 + 相対位置）
                    target1_abs = (
                        cam_tx + target1_rel[0],
                        cam_ty + target1_rel[1],
                        cam_tz + target1_rel[2]
                    )
                    target2_abs = (
                        cam_tx + target2_rel[0],
                        cam_ty + target2_rel[1],
                        cam_tz + target2_rel[2]
                    )

                    # ユークリッド距離
                    dist1 = (target1_abs[0]**2 + target1_abs[1]**2 + target1_abs[2]**2)**0.5
                    dist2 = (target2_abs[0]**2 + target2_abs[1]**2 + target2_abs[2]**2)**0.5
                    e = dist1 - dist2

                    # print(f"[DETECTED] dist1 = {dist1:.3f} m, dist2 = {dist2:.3f} m, e = {e:.3f} m")

                    # 絶対座標を保存しておく（次のループ用）
                    prev_target1_abs = target1_abs
                    prev_target2_abs = target2_abs

                else:
                    # 過去の絶対座標がある場合、現在のカメラ座標との差分で距離を再計算
                    if 'prev_target1_abs' in locals() and 'prev_target2_abs' in locals():
                        vec1 = (
                            prev_target1_abs[0] - cam_tx,
                            prev_target1_abs[1] - cam_ty,
                            prev_target1_abs[2] - cam_tz
                        )
                        vec2 = (
                            prev_target2_abs[0] - cam_tx,
                            prev_target2_abs[1] - cam_ty,
                            prev_target2_abs[2] - cam_tz
                        )
                        dist1 = (vec1[0]**2 + vec1[1]**2 + vec1[2]**2)**0.5
                        dist2 = (vec2[0]**2 + vec2[1]**2 + vec2[2]**2)**0.5
                        e_dist = dist1 - dist2

                        # print(f"[NO DETECT] dist1 = {dist1:.3f} m, dist2 = {dist2:.3f} m, e = {e:.3f} m")
                # 検出された物体が2個のとき --- # 偏差eの計算および、目標物体の絶対座標保存


                # 物体のバウンディングボックスを取得、yolo描画用
                bbox = obj.bounding_box_2d
                if bbox is not None and len(bbox) >= 4:
                    pt1 = (int(bbox[0][0]), int(bbox[0][1]))
                    pt2 = (int(bbox[2][0]), int(bbox[2][1]))

                    color = (0, 255, 0) if obj.tracking_state == sl.OBJECT_TRACKING_STATE.OK else (0, 0, 255)
                    cv2.rectangle(image_ocv, pt1, pt2, color, 2)
                    # 距離を計算
                    x, y, z = obj.position
                    distance = (x**2 + y**2 + z**2)**0.5  # ユークリッド距離

                    # 表示テキストを作成
                    info_text = f"{label} {tracking_state} {distance:.2f}m"

                    # 描画
                    cv2.putText(image_ocv, info_text, (pt1[0], pt1[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                    if len(objects.object_list) > 0:  # 検出物体が1つ以上ある場合
                        center_x_list = []
                        
                        # 検出された全オブジェクトに対してループ
                        for allobj in objects.object_list:
                            bbox = allobj.bounding_box_2d
                            if bbox is not None and len(bbox) >= 4:
                                # バウンディングボックスの中心x座標を計算
                                cx = int((bbox[0][0] + bbox[2][0]) / 2)
                                center_x_list.append(cx)
                        
                        # 平均値を計算
                        if len(center_x_list) > 0:
                            center_x = int(sum(center_x_list) / len(center_x_list))

                    # =====--- サーボモーターPID制御 ---======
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
                    # =====--- サーボモーターPID制御 ---======

                    # =====--- スラスターPID制御 ---====== sequence1、第一段階
                    # 線形速度用のやつ
                    twist = cam_w_pose.twist
                    linear_vel = twist[:3]
                    angular_vel = twist[3:]
                    # print(f"線形速度: vx={linear_vel[0]:.2f}, vy={linear_vel[1]:.2f}, vz={linear_vel[2]:.2f} [m/s]")
                    velocity=math.sqrt(linear_vel[0]**2 + linear_vel[1]**2 + linear_vel[2]**2)
                    # print(f"3方向合成速度: {velocity:.2f} [m/s]")
                    #print(f"----------------------------------------------------")


                    # 時間差を計算する、pid用
                    dt = current_time - prev_time
                    prev_time = current_time

                    # PID制御で推力を算出
                    thrust = compute_thrust(e_dist, velocity, dt, pid, prev_d_err,
                                            slowdown_range=1.0, brake_force=-20, max_output=40)

                    prev_d_err = e_dist

                    # 推力の結果表示（本来はここでUDP送信など）
                    print(f"推力（スラスター出力）: {thrust:.2f}")
                    
                    # UDPで推力を送信
                    send_udp(thrust)

                    # csvログに記録
                    csv_writer.writerow([datetime.now().isoformat(),round(e_dist, 4),round(velocity, 4),round(thrust, 2)])
                    # =====--- スラスターPID制御 ---======



            # 表示するウィンドウ追加
            cv2.imshow("YOLO Detection", image_ocv)
            key = cv2.waitKey(10)
            if key == ord('q'):
                quit = True
                break
            # ----物体検出の描画

        else : 
            time.sleep(0.001)
        
        if quit==True:
            break

    viewer.exit()
    zed.close()

    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # potisional tracking parameters
    parser.add_argument('--input_svo_file', type=str, help='Path to an .svo file, if you want to replay it',default = '') # 被っているからコメントアウト 
    parser.add_argument('--ip_address', type=str, help='IP Adress, in format a.b.c.d:port or a.b.c.d, if you have a streaming setup', default = '')
    parser.add_argument('--resolution', type=str, help='Resolution, can be either HD2K, HD1200, HD1080, HD720, SVGA or VGA', default = '')
    parser.add_argument('--roi_mask_file', type=str, help='Path to a Region of Interest mask file', default = '')
    # yolo parameters
    parser.add_argument('--custom_onnx', type=str, required=True, help='Path to custom ONNX model to use')
    parser.add_argument('--svo', type=str, default=None, help='optional svo file, if not passed, use the plugged camera instead')
    parser.add_argument('--disable_gui', action = 'store_true', help='Flag to disable the GUI to increase detection performances. On low-end hardware such as Jetson Nano, the GUI significantly slows down the detection and increase the memory consumption')
    opt = parser.parse_args()
    # positional tracking parameters
    if (len(opt.input_svo_file)>0 and len(opt.ip_address)>0):
        print("Specify only input_svo_file or ip_address, or none to use wired camera, not both. Exit program")
        exit()
    main(opt)

# 一旦保管、スラスター制御用のコードは後ほど。これはサーボモーター無しの時の比較用に改造予定


'''def main():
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
    ser.close()'''