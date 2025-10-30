# 0806 yoloで2物体検出時に変更
# 0807 targetの絶対座標を保存しておくコードを追記
# サーボモーター実装完了
# スラスターのpid制御を削除、ログ機能はslamの６自由度に変更
# 0828 ヘッドレスモード追加
# 0901 船の制御を削除、追従制御用の直線を作成、描画をできるようにした(ただし改良予定)
# 0902 追従制御用のライン描画を修正、yoloの位置座標補完機能を利用する形に変更
# 0903 ライン作成は一度のみに変更、slamの精度が意外と高いため
# 追従制御を用意
# 着桟目標地点での着桟制御
# distanceによるport stbdの制御はok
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
import os
from datetime import datetime

# ===== サーボ制御設定 =====
SERIAL_PORT = '/dev/serial/by-id/usb-Arduino__www.arduino.cc__0043_8523533303535131C2B1-if00'
BAUD_RATE = 115200
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)

# ===== UDP設定 =====
def send_udp(port,stbd,bow):
    ip = "192.168.0.200"
    # port = 8888 # 名前空間がportでバッティングするため
    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        message = f"$CO1,{int(stbd)},{int(port)},0,{int(bow)},*"
        udp_socket.sendto(message.encode('utf-8'), (ip, 8888))
        print(message)
    except Exception as e:
        print(f"Error sending message: {e}")
    finally:
        udp_socket.close()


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

# =====---CSVログ、slam用---=====
log_dir = "./logs"
os.makedirs(log_dir, exist_ok=True)
time_date = datetime.now().strftime("%Y%m%d_%H%M%S") # yyyymmdd_hhmmssでファイル名に使用
csv_path = os.path.join(log_dir, f"slam_log_{time_date}.csv")
csv_file = open(csv_path, "w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["x", "y", "z", "roll", "pitch", "yaw","stbd","port","bow", "distance"])  # ヘッダー行
# =====---CSVログ、slam用---=====

# =====---追従制御用のラインに関してここから---=====
class LineVisualizer:
    def __init__(self, zed, viewer, gui=True):
        self.zed = zed
        self.viewer = viewer
        self.fixed_line_points = None  # 一度作ったラインを保持
        self.enable_gui = gui # GUIの有効・無効フラグ

        # 保存用: ラインを作ったときの対象の絶対座標（ワールド座標）下二行0904追加
        self.target1_abs = None
        self.target2_abs = None

        # ライン用CSV設定
        log_dir = "./logs"
        os.makedirs(log_dir, exist_ok=True)
        time_date = datetime.now().strftime("%Y%m%d_%H%M%S") # yyyymmdd_hhmmssでファイル名に使用
        self.line_csv_path = os.path.join(log_dir, f"line_log_{time_date}.csv")
        self.line_csv_file = open(self.line_csv_path, "w", newline="")
        self.line_csv_writer = csv.writer(self.line_csv_file)
        self.line_csv_writer.writerow(["timestamp", "point_index", "x", "y", "z"])  # ヘッダー行

    def get_camera_position(self):
        """現在のカメラ位置（ワールド座標）を取得"""
        cam_pose = sl.Pose()
        state = self.zed.get_position(cam_pose, sl.REFERENCE_FRAME.WORLD)
        if state == sl.POSITIONAL_TRACKING_STATE.OK:
            return np.array(cam_pose.get_translation(sl.Translation()).get())
        return None

    def create_line_once(self, target1_abs, target2_abs):
        """
        2物体の中間点とカメラ位置を結ぶ直線を、一度だけ作成
        """
        # すでにラインを作っていたらスキップ
        if self.fixed_line_points is not None:
            return
        
        
        # 外部から渡された target1_abs/target2_abs（ワールド座標）を保存 0904追加
        self.target1_abs = tuple(target1_abs)
        self.target2_abs = tuple(target2_abs)


        # 中間点を計算
        midpoint = (
            (target1_abs[0] + target2_abs[0]) / 2.0,
            (target1_abs[1] + target2_abs[1]) / 2.0,
            (target1_abs[2] + target2_abs[2]) / 2.0
        )

        # カメラ位置を取得
        camera_pos = self.get_camera_position()
        if camera_pos is None:
            return  # SLAMがまだ安定していないときはスキップ

        # サンプリング点で補間
        NUM_SAMPLES = 20
        line_points = []

        index=0
        for t in np.linspace(0.0, 1.0, NUM_SAMPLES):
            px = camera_pos[0] + t * (midpoint[0] - camera_pos[0])
            py = camera_pos[1] + t * (midpoint[1] - camera_pos[1])
            pz = camera_pos[2] + t * (midpoint[2] - camera_pos[2])
            line_points.append((px, py, pz))

            # CSVへ一度だけ書き込む
            index += 1
            timestamp = int(time.time())
            self.line_csv_writer.writerow([timestamp, index, px, py, pz])

        # 固定ラインとして保持
        self.fixed_line_points = line_points

        # 初回描画
        if not self.enable_gui:
            self.redraw_fixed_line()

    def redraw_fixed_line(self):
        """固定されたラインを再描画"""
        if not self.enable_gui:
            if self.fixed_line_points is None:
                return  # まだラインを作っていない
            for p in self.fixed_line_points:
                self.viewer.add_marker(p)
    def close(self):
        self.line_csv_file.close()

# =====---追従制御用のラインに関してここまで---=====

# =====---スラスター制御用の関数---=====
# ===== モード定義 =====
MODE_FOLLOW = 0   # 追従制御
MODE_ALIGN  = 1   # 姿勢制御
MODE_DOCK   = 2   # 着岸
MODE_STOP   = 3   # 停止

# 閾値 [m]
SWITCH_DIST = 5.0   # 追従→姿勢切替距離
DOCK_DIST   = 2.0   # 姿勢→着岸切替距離
STOP_DIST   = 0.5   # 着岸終了距離

# 初期モード
control_mode = MODE_FOLLOW

# ゲイン（必要に応じ調整）
Kp_theta = 1.2
Kd_theta = 0.3
Kp_e     = 0.8

T_left_const  = 60.0
T_right_const = 60.0

def barthing(step,psi,ship_pos, line_p1, line_p2):
    
    if step=="tracking":
        CD=0.5
        # numpy配列化
        ship_pos = np.array(ship_pos[:2])
        p1 = np.array(line_p1[:2])
        p2 = np.array(line_p2[:2])

        # ライン方向ベクトル
        line_vec = p2 - p1
        line_unit = line_vec / np.linalg.norm(line_vec)

        # 船の位置ベクトル
        rel_vec = ship_pos - p1

        # 進行方向成分（ライン上投影距離）
        cd = np.dot(rel_vec, line_unit)

        # 横方向偏差（法線成分、符号付き）
        dev = np.cross(line_unit, rel_vec)  # z成分が偏差の符号を持つ
        if np.isscalar(dev):
            dev = dev  # numpy crossがスカラーを返すケース

        # atan2で目標角度（符号付き）
        alpha = math.atan2(dev, cd)
        e_theta=psi - alpha

        return dev, cd


    if step=="berth":
        stbd=100
        port=-100
        return stbd,port

def stern(step,distance,Kp=0.2, Ki=0.01, Kd=0.1,prev_error=[0.0], integral=[0.0], prev_time=[None]):
    mode=1
    if mode==1 and step=="tracking":
        # 偏差 e = 距離 - 目標距離(1m)
        e = distance - 1
        print("e:",e)

        # 時間差 dt
        now = time.time()
        dt = now - prev_time[0] if prev_time[0] is not None else 0.1
        prev_time[0] = now

        # 積分項と微分項
        integral[0] += e * dt
        derivative = (e - prev_error[0]) / dt if dt > 0 else 0.0
        prev_error[0] = e

        # PID制御出力
        pid_out = Kp * e + Kd * derivative + Ki * integral[0]

        # スラスター出力
        stbd = 100.0 * pid_out
        port = 100.0 * pid_out
        stbd = max(-100, min(100, stbd))
        port = max(-100, min(100, port))
        if e < 0.1:
            step="berth"

        return step, stbd, port
    

    if step=="berth":
        stbd=100
        port=-100
        return step,stbd,port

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
    # tracking_params.set_floor_as_origin = True  # ← これで地面に対して水平固定 これあるとslamが不安定になる
    tracking_params.set_gravity_as_origin = True  # （オプション）IMU重力方向に基づいて水平補正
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
    roi = sl.Mat()
    roi_name = "roi_mask.png"
    roi_param = sl.RegionOfInterestParameters()

    camera_info = zed.get_camera_information()
    # Create OpenGL viewer
    viewer = None # guiの有効無効 下3行
    if not opt.disable_gui:
        viewer = gl.GLViewer()
        viewer.init(camera_info.camera_model)

    py_translation = sl.Translation()
    pose_data = sl.Transform()

    text_translation = ""
    text_rotation = ""

    roi_state = sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.NOT_ENABLED


    objects = sl.Objects() 
    runtime_parameters = sl.RuntimeParameters()
    runtime_parameters.confidence_threshold = 80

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

    # ライン描画、上にclassで本体あり
    line_visualizer = LineVisualizer(zed, viewer if not opt.disable_gui else None, gui=opt.disable_gui) 

    # 制御開始用のフラグ
    cntrl=False
    prev_time_control = None

    # スラスター記録用の変数
    bow=0
    stbd=0
    port=0
    e_distance=0.0

    step="tracking" # 制御ステップ管理用変数

    try: 
        while True:
            if not opt.disable_gui:
                if not viewer.is_available():
                    break
                viewer.extra_markers = [] # guiの有効無効
            status = zed.retrieve_custom_objects(objects, detection_parameters_rt)

            if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS and status == sl.ERROR_CODE.SUCCESS:
                tracking_state = zed.get_position(cam_w_pose,sl.REFERENCE_FRAME.WORLD) #Get the position of the camera in a fixed reference frame (the World Frame)
                tracking_status = zed.get_positional_tracking_status()

                #Get rotation and translation and displays it
                rotation = cam_w_pose.get_rotation_vector()
                translation = cam_w_pose.get_translation(py_translation)
                if tracking_state == sl.POSITIONAL_TRACKING_STATE.OK:
                    text_rotation = str((round(rotation[0], 2), round(rotation[1], 2), round(rotation[2], 2)))
                    text_translation = str((round(translation.get()[0], 2), round(translation.get()[1], 2), round(translation.get()[2], 2)))

                pose_data = cam_w_pose.pose_data(sl.Transform())
                # Update rotation, translation and tracking state values in the OpenGL window
                if not opt.disable_gui: # guiの有効無効
                    viewer.updateData(pose_data, text_translation, text_rotation, tracking_status)

                # If the region of interest auto detection is running, the resulting mask can be saved and reloaded for later use
                if opt.roi_mask_file == "" and roi_state == sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.RUNNING and zed.get_region_of_interest_auto_detection_status() == sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.READY:
                    print("Region Of Interest detection done! Saving into {}".format(roi_name))
                    zed.get_region_of_interest(roi, sl.Resolution(0,0), sl.MODULE.POSITIONAL_TRACKING)
                    roi.write(roi_name)

                roi_state = zed.get_region_of_interest_auto_detection_status()
                
                if not opt.disable_gui: # guiの有効無効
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

                        target1_rel = objs_sorted[0].position  # 相対座標（カメラ基準）
                        target2_rel = objs_sorted[1].position

                        # ======== カメラ座標系距離（YOLO距離と同義）========
                        # obj.position はカメラ原点(0,0,0)から見た位置
                        dist1_cam = np.linalg.norm(target1_rel)
                        dist2_cam = np.linalg.norm(target2_rel)
                        avg_dist_cam = (dist1_cam + dist2_cam) / 2.0

                        # ======== ワールド座標（絶対）に変換 ========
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

                        # 一度だけラインを作成
                        line_visualizer.create_line_once(target1_abs, target2_abs)

                        # ======== SLAMワールド座標系での距離 ========
                        dist1 = np.linalg.norm(np.array(target1_abs) - np.array([cam_tx, cam_ty, cam_tz]))
                        dist2 = np.linalg.norm(np.array(target2_abs) - np.array([cam_tx, cam_ty, cam_tz]))
                        e_distance = (dist1 + dist2) / 2.0

                        # ======== デバッグ表示 ========
                        # print(f"[DETECTED] CameraDist(avg)={avg_dist_cam:.3f}m | WorldDist(avg)={e_distance:.3f}m")

                        # 絶対座標を保存（次ループ用）
                        prev_target1_abs = target1_abs
                        prev_target2_abs = target2_abs


                    else:
                        # 物体が2個検出されなかった場合、過去の絶対座標があればそれを使ってラインを描画
                        if 'prev_target1_abs' in locals() and 'prev_target2_abs' in locals():
                            line_visualizer.create_line_once(prev_target1_abs, prev_target2_abs)

                            # 距離を再計算（ワールド座標系）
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
                            dist1 = np.linalg.norm(vec1)
                            dist2 = np.linalg.norm(vec2)
                            e_distance = (dist1 + dist2) / 2.0

                            # print(f"[NO DETECT] WorldDist(avg)={e_distance:.3f}m")

                    # if len(objects.object_list) == 2:
                    #     # X座標で左→右の順に並べる（相対座標のxを使用）
                    #     objs_sorted = sorted(objects.object_list, key=lambda obj: obj.position[0])

                    #     target1_rel = objs_sorted[0].position  # 相対座標
                    #     target2_rel = objs_sorted[1].position

                    #     # 絶対座標（カメラの現在位置 + 相対位置）
                    #     target1_abs = (
                    #         cam_tx + target1_rel[0],
                    #         cam_ty + target1_rel[1],
                    #         cam_tz + target1_rel[2]
                    #     )
                    #     target2_abs = (
                    #         cam_tx + target2_rel[0],
                    #         cam_ty + target2_rel[1],
                    #         cam_tz + target2_rel[2]
                    #     )
                        
                    #     # === ここで一度だけラインを作る ===
                    #     line_visualizer.create_line_once(target1_abs, target2_abs)

                    #     # ユークリッド距離
                    #     dist1 = (target1_abs[0]**2 + target1_abs[1]**2 + target1_abs[2]**2)**0.5
                    #     dist2 = (target2_abs[0]**2 + target2_abs[1]**2 + target2_abs[2]**2)**0.5
                    #     e_distance = (dist1 + dist2)/2

                    #     # print(f"[DETECTED] dist1 = {dist1:.3f} m, dist2 = {dist2:.3f} m, e = {e:.3f} m")

                    #     # 絶対座標を保存しておく（次のループ用）
                    #     prev_target1_abs = target1_abs
                    #     prev_target2_abs = target2_abs



                    # else:
                    #     # 物体が2個検出されなかった場合、過去の絶対座標があればそれを使ってラインを描画 0903
                    #     if 'prev_target1_abs' in locals() and 'prev_target2_abs' in locals():
                    #         line_visualizer.create_line_once(prev_target1_abs, prev_target2_abs)

                    #     # 過去の絶対座標がある場合、現在のカメラ座標との差分で距離を再計算
                    #     if 'prev_target1_abs' in locals() and 'prev_target2_abs' in locals():
                    #         vec1 = (
                    #             prev_target1_abs[0] - cam_tx,
                    #             prev_target1_abs[1] - cam_ty,
                    #             prev_target1_abs[2] - cam_tz
                    #         )
                    #         vec2 = (
                    #             prev_target2_abs[0] - cam_tx,
                    #             prev_target2_abs[1] - cam_ty,
                    #             prev_target2_abs[2] - cam_tz
                    #         )
                    #         dist1 = (vec1[0]**2 + vec1[1]**2 + vec1[2]**2)**0.5
                    #         dist2 = (vec2[0]**2 + vec2[1]**2 + vec2[2]**2)**0.5
                    #         e_distance = (dist1 + dist2)/2

                            # print(f"[NO DETECT] dist1 = {dist1:.3f} m, dist2 = {dist2:.3f} m, e = {e:.3f} m")
                    
                    # e_distance = (dist1 + dist2)/2
                    # 検出された物体が2個のとき --- # 偏差eの計算および、目標物体の絶対座標保存


                    # 物体のバウンディングボックスを取得、yolo描画用
                    bbox = obj.bounding_box_2d
                    if not opt.disable_gui: # guiの有効無効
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

                # 線形速度用のやつ
                twist = cam_w_pose.twist
                linear_vel = twist[:3]
                angular_vel = twist[3:]
                # print(f"線形速度: vx={linear_vel[0]:.2f}, vy={linear_vel[1]:.2f}, vz={linear_vel[2]:.2f} [m/s]")
                velocity=math.sqrt(linear_vel[0]**2 + linear_vel[1]**2 + linear_vel[2]**2)
                # print(f"3方向合成速度: {velocity:.2f} [m/s]")
                #print(f"----------------------------------------------------")

                # 制御用の変数の変換、座標系が異なるため
                # =====-----変数類-----======
                cam_yaw =rotation[2]/math.pi*180  # ZEDカメラのy軸(カメラのyaw角度)
                ship_yaw= cam_yaw - (current_angle - 90.0)  # 船の進行方向のyaw角度、サーボ角度で補正
                ship_x = translation.get()[2]  # .RIGHT_HANDED_Y_UPにおけるz座標
                ship_y = -translation.get()[0]  # .RIGHT_HANDED_Y_UPにおけるx座標


                # =====-----変数類終了-----======

                # =====---ここに制御を入れましょうスタート---======

                # if cntrl==True:

                # =====---追従制御用のパラメーター---=====
                # ゲイン（実験で調整）
                Kp_theta = 0.05    # 進行方向（ヨー）に対する比例ゲイン
                Kd_theta = 0.01    # ヨー角の微分ゲイン
                Kp_e = 0.01        # クロストラック誤差に対するゲイン（横誤差寄与）

                # 後部スラスター（左右）は固定推力（%や任意単位）。実際に出力する場合は適宜変換
                thrust=40.0
                T_left_const = thrust
                T_right_const = thrust

                # 制御状態変数
                prev_e_theta = 0.0
                prev_time_control = time.time()
                # =====---追従制御用のパラメーターここまで---=====

                # (1) 必要な現在状態の取得
                # 船の現在位置（ワールド）:
                ship_pos = np.array(translation.get())  # (x,y,z)
                # 船のyaw（カメラ/zedから）: ZEDが返す角度単位に注意。ここではラジアンで扱う（変換する）
                zed_euler = cam_w_pose.get_euler_angles()  # [roll, pitch, yaw] - 角度単位がdegの場合は np.deg2rad
                # -> ここでは ZED の euler が度（deg）である想定でラジアンに直す
                ship_yaw = math.radians(zed_euler[2])  # rad

                # （※）カメラと船の相対向きをサーボ角から補正したい場合は下記を利用してください。
                # servo_angle は Arduino に保存している現在のサーボ角（deg）を把握できるならここで読み込み補正。
                # 例: servo_angle = current_angle  # current_angle は既にコード内で保持されている想定
                ship_heading = ship_yaw - math.radians(current_angle - 90.0)
                # ただし、ZEDのyawが既にカメラ向き（=船向きに補正済み）なら servo 補正は不要。

                # (2) ライン情報（作成済みなら line_visualizer にターゲットが入っている）
                if getattr(line_visualizer, "target1_abs", None) is not None and getattr(line_visualizer, "target2_abs", None) is not None:
                    #ライン追従制御

                    #ライン切片
                    L1 = line_visualizer.target1_abs
                    L2 = line_visualizer.target2_abs
                    ship_pos = (translation.get()[0], translation.get()[2]) #船のx,z座標
                    zed_euler = cam_w_pose.get_euler_angles()
                    camera_yaw=math.radians(zed_euler[2])
                    psi = camera_yaw - math.radians(current_angle - 90.0) # current_angleがdegがradか要検証

                    # bow = barthing(psi,ship_pos, (L1[0], L1[2]), (L2[0], L2[2]))
                    step, stbd,port= stern(step, e_distance)
                    
                    # ship_pos = np.array(translation.get())
                    # zed_euler = cam_w_pose.get_euler_angles()
                    # ship_yaw = math.radians(zed_euler[2])

                    # bow, port, stbd, control_mode = control_step(
                    #     ship_pos=ship_pos,
                    #     ship_yaw=ship_yaw,
                    #     target1_abs=line_visualizer.target1_abs,
                    #     target2_abs=line_visualizer.target2_abs,
                    #     current_angle=current_angle
                    # )

                    # send_udp(50, 50, bow)  # 送信
                # =====---ここに制御を入れましょう終了---======

                # =====---slamログ出力用---=====
                rotation = cam_w_pose.get_euler_angles()
                # ログ出力
                csv_writer.writerow([
                    translation.get()[0],  # x
                    translation.get()[1],  # y
                    translation.get()[2],  # z
                    rotation[0],           # roll
                    rotation[1],           # pitch
                    rotation[2],           # yaw 以降下三行追加
                    stbd,
                    port,
                    bow,
                    e_distance
                ])
                # print(f"x={translation.get()[0]:.3f} y={translation.get()[1]:.3f} z={translation.get()[2]:.3f}, roll={rotation[0]:.2f}, pitch={rotation[1]:.2f}, yaw={rotation[2]:.2f} | stbd={stbd} port={port} bow={bow}")
                print("distance={:.2f}m stbd={} port={}".format(e_distance, stbd, port))
                # =====---slamログ出力用---=====

                # 表示するウィンドウ追加
                if not opt.disable_gui:
                    cv2.imshow("YOLO Detection", image_ocv)
                    key = cv2.waitKey(10)
                    if key == ord('q'):
                        quit = True
                        break
                    # if key == ord('c'): # ここコメントアウト、制御ここからはネストをネストを一つ上
                    #     cntrl=True                   
                # ----物体検出の描画

            else : 
                time.sleep(0.001)

            # === 常に固定ラインを描画 === # 0903追加
            line_visualizer.redraw_fixed_line()

            
            if quit==True:
                break
        if not opt.disable_gui and viewer is not None:
            viewer.exit()
            zed.close()
            csv_file.close()
            line_visualizer.close() # ラインcsvファイルの終了
            print("csv,zed,slamの終了")

    except KeyboardInterrupt: # Ctrl+Cで終了
        print("\n[INFO] Ctrl+C detected. Stopping safely...")
    finally:
        zed.close()
        line_visualizer.close() # ラインcsvファイルの終了
        csv_file.close()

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