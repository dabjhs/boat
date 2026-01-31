# 0113 一旦コメントアウトについて 911で検索せよ
# 0107 録画機能を追加
# 速度をとれるようにした、poseの座標系をworldとcameraで分けた
# minimun_distanceを追加 20260125
# minimumでは対応できないため0.8m以下を排除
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
    #ip = "192.168.0.200"
    ip= "255.255.255.255"
    # port = 8888 # 名前空間がportでバッティングするため
    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1) 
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

# =====---追従制御用のラインに関してここから---=====
class LineVisualizer:
    def __init__(self, zed, viewer, gui=True, csv_writer=None):
        self.zed = zed
        self.viewer = viewer
        self.fixed_line_points = None
        self.enable_gui = gui

        # 外部のCSV writer を保存
        self.csv_writer = csv_writer
        self.logging_enabled = csv_writer is not None

        # 保存用: ラインを作ったときの対象の絶対座標（ワールド座標）下二行0904追加
        self.target1_abs = None
        self.target2_abs = None

    def get_camera_position(self):
        cam_pose = sl.Pose()
        state = self.zed.get_position(cam_pose, sl.REFERENCE_FRAME.WORLD)
        if state == sl.POSITIONAL_TRACKING_STATE.OK:
            return np.array(cam_pose.get_translation(sl.Translation()).get())
        return None

    def create_line_once(self, target1_abs, target2_abs):
        if self.fixed_line_points is not None:
            return

        self.target1_abs = tuple(target1_abs)
        self.target2_abs = tuple(target2_abs)

        midpoint = (
            (target1_abs[0] + target2_abs[0]) / 2.0,
            (target1_abs[1] + target2_abs[1]) / 2.0,
            (target1_abs[2] + target2_abs[2]) / 2.0
        )

        camera_pos = self.get_camera_position()
        if camera_pos is None:
            return

        # ---- 保存したい2点 ----
        self.mid = np.array(midpoint, dtype=float)
        self.end = np.array(camera_pos, dtype=float)

        self.fixed_line_points = [self.mid, self.end]

        # ---- CSV 書き込み（メイン CSV に合わせた列順）----
        if self.logging_enabled:
            timestamp = int(time.time())

            # midpoint
            self.csv_writer.writerow([
                "line",
                "", "", "",
                "", "", "",
                "", "", "",
                "", "", "",
                "", "",
                "", "", "", # ここからはspace分を確保
                "", "", "",
                timestamp,
                1,                # point_index
                midpoint[0], midpoint[1], midpoint[2]
            ])

            # camera_pos
            self.csv_writer.writerow([
                "line",
                "", "", "",
                "", "", "",
                "", "", "",
                "", "", "",
                "", "",
                "", "", "", # ここからはspace分を確保
                "", "", "",
                timestamp,
                2,                # point_index
                camera_pos[0], camera_pos[1], camera_pos[2]
            ])
        # サンプリング点で補間
        NUM_SAMPLES = 20
        line_points = []

        index=0
        for t in np.linspace(0.0, 1.0, NUM_SAMPLES):
            px = camera_pos[0] + t * (midpoint[0] - camera_pos[0])
            py = camera_pos[1] + t * (midpoint[1] - camera_pos[1])
            pz = camera_pos[2] + t * (midpoint[2] - camera_pos[2])
            line_points.append((px, py, pz))

        startpoint=[]

        # 固定ラインとして保持
        self.fixed_line_points = line_points

        # 初回描画
        if not self.enable_gui:
            self.redraw_fixed_line()

        self.mid=np.array(midpoint, dtype=float)
        self.end=np.array(camera_pos, dtype=float)

    def redraw_fixed_line(self):
        if self.enable_gui and self.viewer is not None:
            if self.fixed_line_points is None:
                return
            for p in self.fixed_line_points:
                self.viewer.add_marker((p[0], p[1], p[2]))

# =====---追従制御用のラインに関してここまで---=====

# =====---CSVログ、slam用---=====
def log_csv(zed, viewer):
    log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)
    time_date = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(log_dir, f"log_{time_date}.csv")

    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["step","x", "y", "z", "roll", "pitch", "yaw","stbd","port","bow", "distance","ship_yaw","dev","theta","e",
                         "date_time","e_stop","dist_center","vx","vy","vz",
                         "stanp","point_index", "line_x", "line_y", "line_z",# 下のcone6個は新規追加
                         "cone1_x","cone1_y","cone1_z","cone2_x","cone2_y","cone2_z"]) # ヘッダー行

    line_visualizer = LineVisualizer(zed, viewer, gui=True, csv_writer=csv_writer)

    return csv_file, csv_writer, line_visualizer,time_date
# =====---CSVログ、slam用---=====

def wrap_to_180(a):
    return (a + 180) % 360 - 180

def wrap_to_pi(a): # bow_thruster用 
    return (a + math.pi) % (2 * math.pi) - math.pi

def bow_thruster(
    step,            # 制御ステップ
    ship_pos,        # 船の現在位置 (x, z)
    psi,             # 現在のヨー角 [deg]
    L1, L2,          # 目標ラインの2点 (x, z)
    target1_abs,    # コーン1の絶対座標 (x, z)
    target2_abs,    # コーン2の絶対座標 (x, z)
    cd=1.0,          # ルックアヘッド距離[m]
    prev_e1=[0.0],   # 前回誤差を保持
    integral1=[0.0], # 積分項を保持
    prev_time1=[None] # 時間管理
):
    if step=="tracking":
        """
        ライン追従制御（バウスラスター用）
        - 船首角 psi: ψ [rad]
        - ライン L1→L2
        - 船位置 ship_pos
        - cd: ルックアヘッド距離（固定0.5m）
        """
        Kp=0.005 # 比例ゲイン
        Ki=0.0005 # 積分ゲイン
        Kd=0.008 # 微分ゲイン

        # === 1. ライン角 ===
        dx = L2[0] - L1[0]
        dz = L2[1] - L1[1]
        denom = math.hypot(dx, dz) # ユークリッド距離の推定
        if denom < 1e-6:
            return 0.0  # 無効なライン

        course_line = math.degrees(math.atan2(dz, dx))-90

        # === 2. 符号付きクロストラック誤差 ===
        x, z = ship_pos
        sx = x - L1[0]
        sz = z - L1[1]
        vx = dx / denom
        vz = dz / denom
        dev = sx * vz - sz * vx  # dev>0: ラインの片側、dev<0: 逆側

        # === 3. 目標オフセット角 α ===
        alpha = math.degrees(math.atan2(dev, cd))

        # === 4. 目標角度 ===
        theta_target = course_line - alpha

        # === 5. 誤差計算 ===
        e = wrap_to_180(theta_target + psi)

        # === 6. PID時間処理 ===
        now = time.time()
        dt = now - prev_time1[0] if prev_time1[0] is not None else 0.1
        prev_time1[0] = now

        # === 7. 積分・微分 ===
        integral1[0] += e * dt
        derivative0 = (e - prev_e1[0]) / dt if dt > 0 else 0.0
        prev_e1[0] = e

        # === 8. PID制御出力 ===
        pid_out = Kp * e + Kd * derivative0 + Ki * integral1[0]

        # === 9. バウスラスター出力 ===
        bow = 70 * pid_out
        bow = max(-100 ,min(100, bow))  # 制限 [-100, 100]%
        bow=int(bow)

        # === 10. デバッグ用出力 ===
        print(f"[TRACKING] line={course_line:.2f}°, psi={psi:.2f}°, theta_target={theta_target:.2f}°, dev={dev:.3f}m, α={(alpha):.2f}°, e={(e):.2f}°, bow={bow:.2f}")

        return bow, course_line, dev,e
    
    if step=="berth":
        Kp=0.01 # 比例ゲイン
        Ki=0.001 # 積分ゲイン
        Kd=0.008 # 微分ゲイン
        dev=0.0 #記録用

        # === 1. コーン間のライン角度 ===
        dx = target2_abs[0] - target1_abs[0]
        dz = target2_abs[2] - target1_abs[2]
        # dx= target1_abs[0]-target2_abs[0]  # 船首側から見たライン方向に修正
        # dz= target1_abs[2]-target2_abs[2]
        target_line = math.degrees(math.atan2(dz, dx))-90  # ライン角 [deg]  # ラインに直交する目標角度
        theta_target = target_line  # 着桟時はライン角に直交する方向へ向ける

        # === 2. 誤差計算 ===
        # e = wrap_to_180(psi+theta_target)  
        e=psi + theta_target

        # === 3. 時間差分 ===
        now = time.time()
        dt = now - prev_time1[0] if prev_time1[0] is not None else 0.1
        prev_time1[0] = now

        # === 4. 積分項・微分項 ===
        integral1[0] += e * dt
        derivative1 = (e - prev_e1[0]) / dt if dt > 0 else 0.0
        prev_e1[0] = e

        # === 5. PID出力 ===
        pid_out = Kp * e + Kd * derivative1 # + Ki * integral1[0] #pid項、i項一旦コメントアウト 911

        # === 6. バウスラスター出力（制限付き）===
        bow = 70 * pid_out
        bow = int(max(-70, min(70, bow)))

        # === 7. デバッグ出力 ===
        print(f"[ALIGN] line={(target_line):.2f}°, psi={(psi):.2f}°, e={(e):.2f}°, bow={bow:.2f}")

        return bow, target_line, dev, e

def stern(step,dist1,dist2,Kp=0.5, Ki=0.02, Kd=0.2,
          prev_e2=[0.0], 
          integral2=[0.0],integral3=[0.0],integral4=[0.0],
          prev_time2=[None],prev_time3=[None],prev_time4=[None]):
    distance = (dist1 + dist2) / 2.0
    dist_center = dist2 - dist1
    dist_center= -1.0*dist_center # こちらに都合良く停止させるための処理911
    if step=="tracking":
        # 偏差 e = 距離 - 目標切り替え位置距離(1.3m)
        e_stop = distance - 1.3

        # 時間差 dt
        now = time.time()
        dt = now - prev_time2[0] if prev_time2[0] is not None else 0.1
        prev_time2[0] = now

        # 積分項と微分項
        integral2[0] += e_stop * dt
        derivative3 = (e_stop - prev_e2[0]) / dt if dt > 0 else 0.0
        prev_e2[0] = e_stop

        # PID制御出力
        pid_out = Kp * e_stop + Kd * derivative3 + Ki * integral2[0]

        # スラスター出力
        stbd = 40.0 * pid_out
        port = 40.0 * pid_out
        stbd = int(max(-100, min(50, stbd)))
        port = int(max(-100, min(50, port)))
        print(f"距離{e_stop}m")
        if e_stop < 0.1:
            step="berth"

    if step=="berth":
        #--==forward、前方向==--
        # 偏差 e = 距離 - 目標停止距離(1m)

        # 時間差 dt
        now = time.time()
        dt = now - prev_time2[0] if prev_time2[0] is not None else 0.1
        prev_time2[0] = now

        # 積分項と微分項
        integral3[0] += dist_center * dt
        derivative4 = (dist_center - prev_e2[0]) / dt if dt > 0 else 0.0
        prev_e2[0] = dist_center

        # PID制御出力
        Kp_=2.0
        Ki_=0.2
        Kd_=0.1
        pid_out = Kp_ * dist_center + Kd_ * derivative4 # + Ki_ * integral3[0]
        f_stbd = 30 * pid_out
        f_port = 30 * pid_out

        # --==right and left 横方向,rl==--
        e_stop = distance - 1.0
        # 時間差 dt
        now = time.time()
        dt = now - prev_time4[0] if prev_time4[0] is not None else 0.1
        prev_time4[0] = now

        # 積分項と微分項
        integral4[0] += e_stop * dt
        derivative5 = (e_stop - prev_e2[0]) / dt if dt > 0 else 0.0
        prev_e2[0] = e_stop

        # PID制御出力
        pid_out = Kp * e_stop + Kd * derivative5 #+ Ki * integral4[0]
        rl_stbd = -40 * pid_out
        rl_port = +40 * pid_out

        # 縦方向の記録用
        # stbd = f_stbd 
        # port = f_port 

        #横方向の記録用
        # stbd = rl_stbd
        # port = rl_port

        #スラスター出力
        stbd = f_stbd + rl_stbd
        port = f_port + rl_port

        distance = (dist1 + dist2) / 2.0
        stbd = int(max(-50, min(50, stbd)))
        port = int(max(-50, min(50, port)))
    print(f"横e:{e_stop:.2f}m, 前後:{dist_center:.2f}m, スラスター出力stbd:{stbd}, port:{port}")
    return step,stbd,port,e_stop,dist_center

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
    init_params.depth_maximum_distance = 25.0  # Set the maximum depth range to 25 meters
    # init_params.depth_minimum_distance = 1.0 # 追記、最小距離設定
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
    detection_parameters_rt.object_detection_properties.detection_confidence_threshold = 55 #物体検出閾値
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
    pose_cam   = sl.Pose() #速度取るように別途用意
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

    # =====---CSVログ、slam用---=====
    csv_file, csv_writer, line_visualizer,file_names = log_csv(zed, viewer)
    # =====---CSVログ、slam用---=====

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
    print(f"Initial Servo Angle: {current_angle} degrees")
    ser.write(f"{current_angle}\n".encode())
    # PID用変数
    prev_error = 0
    integral = 0
    prev_time = time.time()
    #----ここまでサーボモーター関連

    # ライン描画、上にclassで本体あり
    # line_visualizer = LineVisualizer(zed, viewer if not opt.disable_gui else None, gui=opt.disable_gui) 

    # 制御開始用のフラグ
    cntrl=False
    prev_time_control = None

    # スラスター記録用の変数
    bow=0
    bow_pre=0
    stbd=0
    port=0
    e_distance=0.0
    psi=0.0
    dev=0.0
    theta=0.0
    e_=0.0
    e_stop=0.0
    dist_center=0.0

    step="tracking" # 制御ステップ管理用変数

    # 録画用変数
    video_writer = None
    video_initialized = False
    try:
        while True:

            # 物体検出の描画用変数初期化---
            target1_x = np.nan
            target1_y = np.nan
            target1_z = np.nan
            target2_x = np.nan
            target2_y = np.nan
            target2_z = np.nan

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

                if not video_initialized:
                    height, width = image_ocv.shape[:2]
                    os.makedirs("./logs", exist_ok=True)
                    video_path = os.path.join("./logs", f"yolo_{file_names}.mp4")

                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    fps = 10

                    video_writer = cv2.VideoWriter(
                        video_path,
                        fourcc,
                        fps,
                        (width, height)
                    )
                    video_initialized = True
                

                # print(f"zed_euler:{math.degrees(cam_w_pose.get_euler_angles()[1]):.2f}")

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
                        e_distance = (dist1 + dist2) / 2.0 # 物標距離

                        # ======== デバッグ表示 ========
                        # print(f"[DETECTED] CameraDist(avg)={avg_dist_cam:.3f}m | WorldDist(avg)={e_distance:.3f}m")

                        # 絶対座標を保存（次ループ用）
                        prev_target1_abs = target1_abs
                        prev_target2_abs = target2_abs

                        # csv用に準備、値がない場合はNaNになる
                        target1_x, target1_y, target1_z = target1_abs
                        target2_x, target2_y, target2_z = target2_abs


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
                    # print("current_angle:", current_angle)

                    prev_error = error
                    prev_time = current_time
                    # =====--- サーボモーターPID制御 ---======

                # 線形速度用のやつ
                zed.get_position(pose_cam,   sl.REFERENCE_FRAME.CAMERA) #座標系をworldからcameraに変更、速度取得のため
                twist = pose_cam.twist
                linear_vel = twist[:3]
                angular_vel = twist[3:]
                # print(f"線形速度: vx={linear_vel[0]:.2f}, vy={linear_vel[1]:.2f}, vz={linear_vel[2]:.2f} [m/s]")
                velocity=math.sqrt(linear_vel[0]**2 + linear_vel[1]**2 + linear_vel[2]**2)
                # print(f"3方向合成速度: {velocity:.2f} [m/s]")
                #print(f"----------------------------------------------------")

                # =====---ここに制御を入れましょうスタート---======

                if cntrl==True:

                    # 制御状態変数
                    prev_e_theta = 0.0
                    prev_time_control = time.time()
                    # =====---追従制御用のパラメーターここまで---=====

                    # ライン情報（作成済みなら line_visualizer にターゲットが入っている）
                    if getattr(line_visualizer, "target1_abs", None) is not None and getattr(line_visualizer, "target2_abs", None) is not None:
                        #ライン追従制御

                        L1 = line_visualizer.mid
                        L2 = line_visualizer.end

                        # ship_pos を world-frame の (x,z) にする
                        ship_pos = (translation.get()[0], translation.get()[2]) #船のx,z座標
                        zed_euler = cam_w_pose.get_euler_angles()
                        camera_yaw=math.degrees(zed_euler[2]) #弧度法に変換
                        psi = camera_yaw - (current_angle - 90.0) #弧度法で計算、psiはカメラ角度-サーボモータ角度(-90で正面)

                        # スラスター計算用関数
                        step, stbd,port,e_stop,dist_center= stern(step, dist1,dist2)
                        bow,theta,dev,e_= bow_thruster(step,ship_pos,psi, (L1[0], L1[2]), (L2[0], L2[2]),target1_abs, target2_abs)
                        # print("distance={:.3f} stbd={} port={}".format(e_distance, stbd, port))

                        # # 平均化フィルター
                        # bow = int((bow_ + bow_pre) / 2)
                        # bow_pre = bow_
                        
                        send_udp(0.7*port, 0.7*stbd, bow)  # 送信
                # =====---ここに制御を入れましょう終了---======

                # =====---slamログ出力用---=====
                rotation = cam_w_pose.get_euler_angles()
                nowtime = datetime.now().strftime("%Y%m%d_%H%M%S.%f")[:-1] #100ms
                # ログ出力
                csv_writer.writerow([
                    step,
                    translation.get()[0],  # x
                    translation.get()[1],  # y
                    translation.get()[2],  # z
                    rotation[0],           # roll
                    rotation[1],           # pitch
                    rotation[2],           # yaw 以降下三行追加
                    stbd,
                    port,
                    bow,
                    e_distance,
                    psi,
                    dev,
                    theta,
                    e_, #ここまではspace追加前に作ったもの、追加でログを記録するのは以下になる予定
                    nowtime,
                    e_stop,
                    dist_center,
                    linear_vel[0], # 線速度の測定、xyzの順
                    linear_vel[1],
                    linear_vel[2],
                    "","","","","", #ライン用予備行
                    target1_x,
                    target1_y,
                    target1_z,
                    target2_x,
                    target2_y,
                    target2_z
                ])
                if video_initialized:
                    video_writer.write(image_ocv)
                # print(f"x={translation.get()[0]:.3f} y={translation.get()[1]:.3f} z={translation.get()[2]:.3f}, roll={rotation[0]:.2f}, pitch={rotation[1]:.2f}, yaw={rotation[2]:.2f} | stbd={stbd} port={port} bow={bow}")
                # print("bow={}".format(bow))
                # =====---slamログ出力用---=====

                # 表示するウィンドウ追加
                if not opt.disable_gui:
                    cv2.imshow("YOLO Detection", image_ocv)
                    key = cv2.waitKey(10)
                    if key == ord('q'):
                        quit = True
                        break
                    if key == ord('c'): # ここコメントアウト、制御ここからはネストをネストを一つ上にあげた
                        cntrl=True                   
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
            try:
                line_visualizer.close()
            except: # ラインcsvファイルの終了
                print("line csv file was not created.")
            print("csv,zed,slamの終了")

    except KeyboardInterrupt: # Ctrl+Cで終了
        print("\n[INFO] Ctrl+C detected. Stopping safely...")
    finally:
        if video_writer is not None:
            video_writer.release()
        zed.close()
        try:
            line_visualizer.close()
        except: # ラインcsvファイルの終了
            print("line csv file was not created.")
        csv_file.close()
        fin_servo = 90
        ser.write(f"{fin_servo}\n".encode())
        send_udp(0, 0, 0)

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