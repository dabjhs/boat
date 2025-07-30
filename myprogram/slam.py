# 速度取れた、大抵の変数は内部で使えるようにした
# 物票の距離差は取れた
# 実験で使ったのはこれ
import argparse
import cv2
import numpy as np
import csv
from datetime import datetime
import pyzed.sl as sl
import ogl_viewer.viewer as gl
import cv_viewer.tracking_viewer as cv_viewer
import math
import time
import socket
import ogl_viewer.tracking_viewer as gl

# 緊急停止コマンド
import threading
stop_flag = False
# 緊急停止コマンドを受信するスレッド
def udp_listener():
    global stop_flag
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("ubuntu.local", 9999))
    while True:
        data, _ = sock.recvfrom(1024)
        if data.decode().strip().upper() == "STOP":
            print("停止")
            stop_flag = True
            break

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

# d項に速度を使うやつ
def compute_v_thrust(d_err, speed, dt, pid, prev_d_err,
                                 slowdown_range=1.0, brake_force=-20, max_output=40):
    # D項に速度を使う
    thrust = pid.Kp * d_err + pid.Ki * pid.integral + pid.Kd * (-speed)
    pid.integral += d_err * dt

    # オーバーシュート制御や制動などは従来通り追加
    if abs(d_err) < slowdown_range:
        thrust *= max(0.1, 1.0 - abs(d_err) / slowdown_range)
    if prev_d_err * d_err < 0:
        thrust = brake_force

    return max(min(thrust, max_output), -max_output)

def send_udp(thrust, ip='192.168.0.200', port=8888):
    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)  # ブロードキャスト有効化
    try:
        message = f"$CO1,{int(thrust)},{int(thrust)},0,0,*"
        udp_socket.sendto(message.encode('utf-8'), (ip, port))
        print(f"Message '{message}' sent to {ip}:{port}")
        print("message")
    except Exception as e:
        print(f"Error sending message: {e}")
    finally:
        udp_socket.close()

# 停止用
threading.Thread(target=udp_listener, daemon=True).start()

def __main(opt: argparse.Namespace):

    print("Initializing Camera...")
    zed = sl.Camera()

    input_type = sl.InputType()
    if opt.svo is not None:
        input_type.set_from_svo_file(opt.svo)

    # Create a InitParameters object and set configuration parameters
    init_params = sl.InitParameters(input_t=input_type, svo_real_time_mode=True)
    init_params.coordinate_units = sl.UNIT.METER
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    init_params.depth_maximum_distance = 50
    is_playback = opt.svo is not None and len(opt.svo) > 0  # Defines if an SVO is used

    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        print(f"Camera Open : {repr(status)}. Exit program.")
        exit()
    camera_configuration = zed.get_camera_information().camera_configuration
    print("Initializing Camera... DONE")

    # Enable positional tracking module
    print("Enabling Positional Tracking...")

    # センサーフュージョンを有効にし、初期位置を原点に設定,velocity
    tracking_params = sl.PositionalTrackingParameters()
    tracking_params.enable_imu_fusion = True
    tracking_params.set_as_static = False
    tracking_params.set_initial_world_transform(sl.Transform())

    zed.enable_positional_tracking(tracking_params)

    runtime = sl.RuntimeParameters()
    # pose = sl.Pose() #sl.poseを取得してるところが下にあるからコメントアウト

    status = zed.enable_positional_tracking(tracking_params)  # positional_tracking_parameters→tracking_params
    if status != sl.ERROR_CODE.SUCCESS:
        print(f"Positional Tracking enable : {repr(status)}. Exit program.")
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

    global quit_bool
    quit_bool=False

    # PID初期化----
    pid = PIDController(Kp=20, Ki=0.0, Kd=10)
    prev_d_err = 0.0
    last_time = time.time()
    distance_diff=5
    #-----

    # ログファイルの初期化-----
    now_str = datetime.now().strftime("%Y-%m-%d_%H%M")
    log_filename = f"thrust_log_{now_str}.csv"
    log_file = open(log_filename, mode='w', newline='')
    csv_writer = csv.writer(log_file)
    csv_writer.writerow(["timestamp", "distance_diff[m]", "velocity[m/s]", "thrust"])
    #-----

    if not opt.disable_gui:
        image_aspect_ratio = camera_configuration.resolution.width / camera_configuration.resolution.height
        requested_low_res_w = min(1280, camera_configuration.resolution.width)

        display_resolution = sl.Resolution(requested_low_res_w, requested_low_res_w / image_aspect_ratio)
        image_scale = [display_resolution.width / camera_configuration.resolution.width,
                       display_resolution.height / camera_configuration.resolution.height]
        image_left_ocv = np.full((display_resolution.height, display_resolution.width, 4), [245, 239, 239, 255], np.uint8)

        # Utilities for tracks view
        camera_config = zed.get_camera_information().camera_configuration
        tracks_resolution = sl.Resolution(400, display_resolution.height)
        track_view_generator = cv_viewer.TrackingViewer(tracks_resolution, camera_config.fps, init_params.depth_maximum_distance * 1000, 2)
        track_view_generator.set_camera_calibration(camera_config.calibration_parameters)
        image_track_ocv = np.zeros((tracks_resolution.height, tracks_resolution.width, 4), np.uint8)

        # Will store the 2D image and tracklet views
        global_image = np.full((display_resolution.height, display_resolution.width + tracks_resolution.width, 4), [245, 239, 239, 255], np.uint8)
        viewer = gl.GLViewer()
        pc_resolution = sl.Resolution(requested_low_res_w, requested_low_res_w / image_aspect_ratio)
        viewer.init(zed.get_camera_information().camera_model, pc_resolution, obj_param.enable_tracking)
        point_cloud = sl.Mat(pc_resolution.width, pc_resolution.height, sl.MAT_TYPE.F32_C4, sl.MEM.CPU)
        objects = sl.Objects()
        image_left = sl.Mat()
        cam_w_pose = sl.Pose()
        image_scale = (display_resolution.width / camera_config.resolution.width, display_resolution.height / camera_config.resolution.height)

    objects = sl.Objects()
    runtime_parameters = sl.RuntimeParameters()
    runtime_parameters.confidence_threshold = 50
    window_name = "ZED | 3D View tracking"
    gl_viewer_available = True
    while not stop_flag:
        while 1:
            if not opt.disable_gui and (zed.grab(runtime_parameters) != sl.ERROR_CODE.SUCCESS or quit_bool):
                break
            if opt.disable_gui and (zed.grab(runtime_parameters) != sl.ERROR_CODE.SUCCESS or quit_bool or not gl_viewer_available):
                break
            status = zed.retrieve_custom_objects(objects, detection_parameters_rt)# ここが検出箇所
            if status == sl.ERROR_CODE.SUCCESS:
                # 物体リストを左から順にソート（bounding_box[0][0]でx座標を基準に）
                sorted_objects = sorted(objects.object_list, key=lambda obj: obj.bounding_box[0][0])

                # 物体が2つ以上検出されている場合
                if len(sorted_objects) >= 2:
                    # 最初の物体と2番目の物体を取得
                    first_obj = sorted_objects[0]
                    second_obj = sorted_objects[1]

                    # 物体1と物体2の位置（obj_position）を取得
                    position_first = first_obj.position
                    position_second = second_obj.position

                    # 物体1と物体2の間の距離を計算（ユークリッド距離）
                    distance_diff = np.linalg.norm(position_first)-np.linalg.norm(position_second) #ここで距離の差を出している

                    # 結果を出力
                    print(f"Distance difference between the leftmost object and the second object: {distance_diff:.2f} meters")
                else:
                    print("Not enough objects detected to calculate the distance difference.")


                if not opt.disable_gui:
                    zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA, sl.MEM.CPU, pc_resolution)
                    zed.get_position(cam_w_pose, sl.REFERENCE_FRAME.CAMERA)  # sl.REFERENCE_FRAME.WORLD to sl.REFERENCE_FRAME.CAMERA
                    zed.retrieve_image(image_left, sl.VIEW.LEFT, sl.MEM.CPU, display_resolution)
                    image_render_left = image_left.get_data()
                    np.copyto(image_left_ocv, image_render_left)
                    track_view_generator.generate_view(objects, image_left_ocv, image_scale, cam_w_pose, image_track_ocv, objects.is_tracked)
                    global_image = cv2.hconcat([image_left_ocv, image_track_ocv])
                    viewer.updateData(point_cloud, objects)

                    gl_viewer_available = viewer.is_available()

                    cv2.imshow(window_name, global_image)
                
                # 線形速度用のやつ
                twist = cam_w_pose.twist
                linear_vel = twist[:3]
                angular_vel = twist[3:]
                print(f"線形速度: vx={linear_vel[0]:.2f}, vy={linear_vel[1]:.2f}, vz={linear_vel[2]:.2f} [m/s]")
                velocity=math.sqrt(linear_vel[0]**2 + linear_vel[1]**2 + linear_vel[2]**2)
                print(f"3方向合成速度: {velocity:.2f} [m/s]")
                print(f"----------------------------------------------------")


                # 時間差を計算する、pid用
                current_time = time.time()
                dt = current_time - last_time
                last_time = current_time

                # PID制御で推力を算出
                thrust = compute_thrust(distance_diff, velocity, dt, pid, prev_d_err,
                                        slowdown_range=1.0, brake_force=-20, max_output=40)

                prev_d_err = distance_diff

                # 推力の結果表示（本来はここでUDP送信など）
                print(f"推力（スラスター出力）: {thrust:.2f}")
                
                # UDPで推力を送信
                send_udp(thrust)

                # csvログに記録
                csv_writer.writerow([datetime.now().isoformat(),round(distance_diff, 4),round(velocity, 4),round(thrust, 2)])
                pass 
                key = cv2.waitKey(10)
                if key == ord('q'):
                    quit_bool = True
                if key == ord('i'):
                    track_view_generator.zoomIn()
                if key == ord('o'):
                    track_view_generator.zoomOut()

            if is_playback and zed.get_svo_position() == zed.get_svo_number_of_frames() - 1:
                quit_bool = True

        if not opt.disable_gui:
            viewer.exit()
            point_cloud.free()
            image_left.free()

        # ログファイルを閉じる
        log_file.close()

        # スラスター停止
        send_udp(0)

        # カメラを閉じる
        zed.disable_object_detection()
        zed.close()

        if quit_bool:
            break
    


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--custom_onnx', type=str, required=True, help='Path to custom ONNX model to use')
    parser.add_argument('--svo', type=str, default=None, help='optional svo file, if not passed, use the plugged camera instead')
    parser.add_argument('--disable_gui', action='store_true', help='Flag to disable the GUI to increase detection performances. On low-end hardware such as Jetson Nano, the GUI significantly slows down the detection and increase the memory consumption')
    opt = parser.parse_args()
    __main(opt)

