import argparse
import cv2
import numpy as np
import csv
from datetime import datetime
import pyzed.sl as sl
import ogl_viewer.viewer as gly # yolo用opengl
import cv_viewer.tracking_viewer as cv_viewer
import math
import time
import socket
import ogl_viewer.tracking_viewer as glt # tracking用opengl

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

# positional tracking

def main(opt):
    # print("Initializing Camera...")
    # init_params = sl.InitParameters(camera_resolution=sl.RESOLUTION.HD720,
    #                              coordinate_units=sl.UNIT.METER,
    #                              coordinate_system=sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP)
    # parse_args(init_params, opt)

    zed = sl.Camera()

    input_type = sl.InputType()
    if opt.svo is not None:
        input_type.set_from_svo_file(opt.svo)

    # Create a InitParameters object and set configuration parameters
    init_params = sl.InitParameters(input_t=input_type, svo_real_time_mode=True)
    init_params.coordinate_units = sl.UNIT.METER #コメントアウト予定 
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP #コメントアウト予定 
    init_params.depth_maximum_distance = 50
    is_playback = opt.svo is not None and len(opt.svo) > 0 # Defines if an SVO is used

    # カメラパラメータの初期化
    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        print(f"Camera Open : {repr(status)}. Exit program.")
        exit(1)
    camera_configuration = zed.get_camera_information().camera_configuration
    print("Initializing Camera... DONE")

    # ポジショントラッキングの動作ステータス
    print("Enabling Positional Tracking...")
    positional_tracking_parameters = sl.PositionalTrackingParameters()
    # If the camera is static in space, enabling this setting below provides better depth quality and faster computation
    # positional_tracking_parameters.set_as_static = True
    status = zed.enable_positional_tracking(positional_tracking_parameters)
    if status != sl.ERROR_CODE.SUCCESS:
        print(f"Positional Tracking enable : {repr(status)}. Exit program.")
        zed.close()
        exit()
    print("Enabling Positional Tracking... DONE")

    # 物体検出の動作ステータス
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

    quit_bool = False
    #------ここからyolo------
    if not opt.disable_gui:
        image_aspect_ratio = camera_configuration.resolution.width/camera_configuration.resolution.height
        requested_low_res_w = min(1280, camera_configuration.resolution.width)

        # display_resolution = sl.Resolution(requested_low_res_w, requested_low_res_w/image_aspect_ratio)
        display_resolution = sl.Resolution(int(requested_low_res_w), int(requested_low_res_w / image_aspect_ratio))# こっちに変更した
        image_scale = [display_resolution.width / camera_configuration.resolution.width,
                       display_resolution.height / camera_configuration.resolution.height]
        image_left_ocv = np.full((display_resolution.height, display_resolution.width, 4), [245, 239, 239,255], np.uint8)

        # Utilities for tracks view
        camera_config = zed.get_camera_information().camera_configuration
        tracks_resolution = sl.Resolution(400, display_resolution.height)
        # track_view_generator = cv_viewer.TrackingViewer(tracks_resolution, camera_config.fps, init_params.depth_maximum_distance*1000, 2)
        # track_view_generator.set_camera_calibration(camera_config.calibration_parameters)

        track_view_generator = cv_viewer.TrackingViewer(tracks_resolution, camera_config.fps, init_params.depth_maximum_distance*1000, 2)
        track_view_generator.set_camera_calibration(camera_config.calibration_parameters)
        image_track_ocv = np.zeros((tracks_resolution.height, tracks_resolution.width, 4), np.uint8)

        # Will store the 2D image and tracklet views 
        global_image = np.full((display_resolution.height, display_resolution.width+tracks_resolution.width, 4), [245, 239, 239,255], np.uint8)
        viewery = gly.GLViewer()
        # pc_resolution = sl.Resolution(requested_low_res_w, requested_low_res_w / image_aspect_ratio) 
        # pc_resolution = sl.Resolution(int(requested_low_res_w), int(requested_low_res_w / image_aspect_ratio)) # こっちに変更した
        height = int(requested_low_res_w / image_aspect_ratio) # ここと下の行追記、上は一時コメントアウト

        #----
        requested_low_res_w = min(1280, camera_configuration.resolution.width)
        display_width = int(requested_low_res_w)
        display_height = int(requested_low_res_w / image_aspect_ratio)

        pc_resolution = sl.Resolution(display_width, display_height)
        point_cloud = sl.Mat(display_width, display_height, sl.MAT_TYPE.F32_C4, sl.MEM.CPU)
        viewery.init(zed.get_camera_information().camera_model, pc_resolution, obj_param.enable_tracking)

        #----
        pc_resolution = sl.Resolution(int(requested_low_res_w), height) # 追記
        # viewery.init(zed.get_camera_information().camera_model, pc_resolution, obj_param.enable_tracking)# 一時コメントアウト
        # point_cloud = sl.Mat(pc_resolution.width, pc_resolution.height, sl.MAT_TYPE.F32_C4, sl.MEM.CPU)
        objects = sl.Objects()
        # image_left = sl.Mat()
        # cam_w_pose = sl.Pose()
        image_scale = (display_resolution.width/camera_configuration.resolution.width,display_resolution.height/camera_configuration.resolution.height)
    
    image_left = sl.Mat() # 上のところでコメントアウトしたから
    camera_pose = sl.Pose() #ここyoloには無いやつ
    objects = sl.Objects() 
    runtime_parameters = sl.RuntimeParameters()
    runtime_parameters.confidence_threshold = 50
    window_name = "ZED | 3D View tracking"
    gl_viewer_available = True

    # ----positionインサートここから-----
    # ifブロックのコメントアウトは完成版で削除
    if len(opt.roi_mask_file) > 0:
        # mask_roi = sl.Mat()
        # err = mask_roi.read(opt.roi_mask_file)
        err=image_left.read(opt.roi_mask_file)
        if err == sl.ERROR_CODE.SUCCESS:
            # zed.set_region_of_interest(mask_roi, [sl.MODULE.ALL])
            zed.set_region_of_interest(image_left, [sl.MODULE.ALL])
        else:
            print(f"Error loading Region of Interest file {opt.roi_mask_file}. Please check the path.")

    tracking_params = sl.PositionalTrackingParameters() #set parameters for Positional Tracking
    tracking_params.enable_imu_fusion = True
    tracking_params.mode = sl.POSITIONAL_TRACKING_MODE.GEN_1
    status = zed.enable_positional_tracking(tracking_params) #enable Positional Tracking
    if status != sl.ERROR_CODE.SUCCESS:
        print("[Sample] Enable Positional Tracking : "+repr(status)+". Exit program.")
        zed.close()
        exit()

    # runtime = sl.RuntimeParameters() # かぶり
    # camera_pose = sl.Pose() # かぶり

    # ----positionインサートここまで-----

    while 1:
        while viewery.is_available(): #ここのみpositional tracking、vier trueかつwhile true
            if not opt.disable_gui and (zed.grab(runtime_parameters) != sl.ERROR_CODE.SUCCESS or quit_bool):
                break
            if opt.disable_gui and (zed.grab(runtime_parameters) != sl.ERROR_CODE.SUCCESS or quit_bool or not gl_viewer_available):
                break

            # デバッグ用---
            err = zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA, sl.MEM.CPU, pc_resolution)
            if err != sl.ERROR_CODE.SUCCESS:
                print("[ERROR] retrieve_measure failed:", err)
                continue
            # ----
            print("PC resolution:", pc_resolution.width, pc_resolution.height)
            print("Image resolution:", camera_configuration.resolution.width, camera_configuration.resolution.height)
            print("PC init:", point_cloud.is_init(), "Ptr:", point_cloud.get_pointer())


            # ------positionインサートここから---
            # If there is a part of the image containing a static zone, the tracking accuracy will be significantly impacted
            # The region of interest auto detection is a feature that can be used to remove such zone by masking the irrelevant area of the image.
            # The region of interest can be loaded from a file :
            # roi = sl.Mat() #かぶり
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
            viewert = glt.GLViewer()
            viewert.init(camera_info.camera_model)
            py_translation = sl.Translation()
            pose_data = sl.Transform()

            text_translation = ""
            text_rotation = ""

            roi_state = sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.NOT_ENABLED
            # ------positionインサートここまで---
            
            status = zed.retrieve_custom_objects(objects, detection_parameters_rt)
            # if status == sl.ERROR_CODE.SUCCESS: # ここは削除
            if status == sl.ERROR_CODE.SUCCESS and zed.grab(runtime_parameters) == sl.ERROR_CODE.SUCCESS: # 物体検出okかつposition track ok
                if not opt.disable_gui:
                    zed.retrieve_measure(point_cloud, sl.MEASURE.XYZRGBA, sl.MEM.CPU, pc_resolution)
                    zed.get_position(camera_pose, sl.REFERENCE_FRAME.WORLD)
                    zed.retrieve_image(image_left, sl.VIEW.LEFT, sl.MEM.CPU, display_resolution)
                    image_render_left = image_left.get_data()
                    np.copyto(image_left_ocv,image_render_left)
                    track_view_generator.generate_view(objects, image_left_ocv,image_scale ,camera_pose, image_track_ocv, objects.is_tracked)
                    global_image = cv2.hconcat([image_left_ocv,image_track_ocv])
                    viewery.updateData(point_cloud, objects)

                    gl_viewer_available = viewert.is_available() # ここ注意viewerからvieweryに変更

                    cv2.imshow(window_name, global_image)
                    key = cv2.waitKey(10)
                    if key == ord('q'):
                        quit_bool = True
                    if key == ord('i'):
                        track_view_generator.zoomIn()
                    if key == ord('o'):
                        track_view_generator.zoomOut()
                
                # ここからpositionインサート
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
                viewert.updateData(pose_data, text_translation, text_rotation, tracking_status)

                # If the region of interest auto detection is running, the resulting mask can be saved and reloaded for later use
                if opt.roi_mask_file == "" and roi_state == sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.RUNNING and zed.get_region_of_interest_auto_detection_status() == sl.REGION_OF_INTEREST_AUTO_DETECTION_STATE.READY:
                    print("Region Of Interest detection done! Saving into {}".format(roi_name))
                    zed.get_region_of_interest(image_left, sl.Resolution(0,0), sl.MODULE.POSITIONAL_TRACKING)
                    image_left.write(roi_name)

                roi_state = zed.get_region_of_interest_auto_detection_status()
            else : 
                time.sleep(0.001)
            # ここまでpositionインサート

            if is_playback and zed.get_svo_position() == zed.get_svo_number_of_frames() - 1:
                quit_bool = True

        if not opt.disable_gui:
            viewery.exit()
            point_cloud.free()
            image_left.free()
        zed.disable_object_detection()
        zed.close()
        viewert.exit()
        #------ここまでyolo------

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