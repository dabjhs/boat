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

# slam検証用 1225

# =====---CSVログ、slam用---=====
def log_csv(zed, viewer):
    log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)
    time_date = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(log_dir, f"log_{time_date}.csv")

    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "time",
        "x","y","z",
        "roll","pitch","yaw",
        "deg_roll","deg_pitch","deg_yaw",
        "vx","vy","vz"
    ])
    return csv_file, csv_writer


# =====---CSVログ、slam用---=====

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

def main(opt):
    init_params = sl.InitParameters(camera_resolution=sl.RESOLUTION.HD720,
                                 coordinate_units=sl.UNIT.METER,
                                 coordinate_system=sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP)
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

    tracking_params = sl.PositionalTrackingParameters() #set parameters for Positional Tracking
    tracking_params.enable_imu_fusion = True
    if opt.no_imu:
        tracking_params.enable_imu_fusion = False
        print("[Sample] IMU fusion is disabled.")
    tracking_params.set_gravity_as_origin = True
    tracking_params.mode = sl.POSITIONAL_TRACKING_MODE.GEN_1
    status = zed.enable_positional_tracking(tracking_params) #enable Positional Tracking
    if status != sl.ERROR_CODE.SUCCESS:
        print("[Sample] Enable Positional Tracking : "+repr(status)+". Exit program.")
        zed.close()
        exit()

    runtime = sl.RuntimeParameters()
    camera_pose = sl.Pose()
    pose_cam   = sl.Pose()#速度取るように別途用意

    roi = sl.Mat()
    roi_name = "roi_mask.png"
    roi_param = sl.RegionOfInterestParameters()

    camera_info = zed.get_camera_information()
    # Create OpenGL viewer
    viewer = gl.GLViewer()
    viewer.init(camera_info.camera_model)
    py_translation = sl.Translation()
    pose_data = sl.Transform()

    text_translation = ""
    text_rotation = ""

    roi_state = sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.NOT_ENABLED

    # =====---CSVログ、slam用---=====
    csv_file, csv_writer = log_csv(zed, viewer)

    try:
        while viewer.is_available():
            if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
                tracking_state = zed.get_position(camera_pose,sl.REFERENCE_FRAME.WORLD) #Get the position of the camera in a fixed reference frame (the World Frame)
                tracking_status = zed.get_positional_tracking_status()

                #Get rotation and translation and displays it
                if tracking_state == sl.POSITIONAL_TRACKING_STATE.OK:
                    rotation = camera_pose.get_rotation_vector()
                    translation = camera_pose.get_translation(py_translation)
                    text_rotation = str((round(rotation[0], 2), round(rotation[1], 2), round(rotation[2], 2)))
                    text_translation = str((round(translation.get()[0], 2), round(translation.get()[1], 2), round(translation.get()[2], 2)))

                pose_data = camera_pose.pose_data(sl.Transform())
                # Update rotation, translation and tracking state values in the OpenGL window
                viewer.updateData(pose_data, text_translation, text_rotation, tracking_status)

                # If the region of interest auto detection is running, the resulting mask can be saved and reloaded for later use
                if opt.roi_mask_file == "" and roi_state == sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.RUNNING and zed.get_region_of_interest_auto_detection_status() == sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.READY:
                    print("Region Of Interest detection done! Saving into {}".format(roi_name))
                    zed.get_region_of_interest(roi, sl.Resolution(0,0), sl.MODULE.POSITIONAL_TRACKING)
                    roi.write(roi_name)

                roi_state = zed.get_region_of_interest_auto_detection_status()

                # =====---CSVログ、slam用---=====

                # =====---slamログ出力用---=====
                translation = camera_pose.get_translation(py_translation)
                rotation = camera_pose.get_euler_angles()
                nowtime = datetime.now().strftime("%Y%m%d_%H%M%S.%f")[:-1]
                zed.get_position(pose_cam,   sl.REFERENCE_FRAME.CAMERA)
                twist = pose_cam.twist
                linear_vel = twist[:3]
                # ログ出力
                csv_writer.writerow([
                    nowtime,
                    translation.get()[0],  # x
                    translation.get()[1],  # y
                    translation.get()[2],  # z
                    rotation[0],           # roll
                    rotation[1],           # pitch
                    rotation[2],           # yaw
                    math.degrees(rotation[0]), # deg_roll
                    math.degrees(rotation[1]), # deg_pitch
                    math.degrees(rotation[2]), # deg_yaw
                    linear_vel[0], # 線速度x
                    linear_vel[1], # 線速度y
                    linear_vel[2], # 線速度z
                ])
                print("roll:{:.2f}, pitch:{:.2f}, yaw:{:.2f} [deg]".format(math.degrees(rotation[0]),math.degrees(rotation[1]),math.degrees(rotation[2])))

            else : 
                time.sleep(0.001)
        
    except KeyboardInterrupt: # Ctrl+Cで終了
        print("\n[INFO] Ctrl+C detected. Stopping safely...")
    finally:
        viewer.exit()
        zed.close()
        csv_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_svo_file', type=str, help='Path to an .svo file, if you want to replay it',default = '')
    parser.add_argument('--ip_address', type=str, help='IP Adress, in format a.b.c.d:port or a.b.c.d, if you have a streaming setup', default = '')
    parser.add_argument('--resolution', type=str, help='Resolution, can be either HD2K, HD1200, HD1080, HD720, SVGA or VGA', default = '')
    parser.add_argument('--roi_mask_file', type=str, help='Path to a Region of Interest mask file', default = '')
    parser.add_argument('--no_imu', action='store_true', help='Disable imu')
    opt = parser.parse_args()
    if (len(opt.input_svo_file)>0 and len(opt.ip_address)>0):
        print("Specify only input_svo_file or ip_address, or none to use wired camera, not both. Exit program")
        exit()
    main(opt)