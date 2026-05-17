import ctypes
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np


WIN_BUFF_SIZE = 2048
AS_LISTENNER_TYPE_USB = 0
AS_MEDIA_TYPE_DEPTH = 0
AS_MEDIA_TYPE_RGB = 1


class AS_Frame_s(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("width", ctypes.c_uint),
        ("height", ctypes.c_uint),
        ("data", ctypes.c_void_p),
        ("size", ctypes.c_uint),
        ("bufferSize", ctypes.c_uint),
        ("frameId", ctypes.c_uint),
        ("ts", ctypes.c_ulonglong),
    ]


class AS_SDK_Data_s(ctypes.Structure):
    _fields_ = [
        ("depthImg", AS_Frame_s),
        ("rgbImg", AS_Frame_s),
        ("irImg", AS_Frame_s),
        ("pointCloud", AS_Frame_s),
        ("yuyvImg", AS_Frame_s),
        ("peakImg", AS_Frame_s),
        ("mjpegImg", AS_Frame_s),
    ]


class AS_STREAM_Param_s(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("fps", ctypes.c_int),
    ]


class AS_USB_DEV_ATTR_S(ctypes.Structure):
    _fields_ = [
        ("vid", ctypes.c_int),
        ("pid", ctypes.c_int),
        ("serial", ctypes.c_char * 64),
        ("bnum", ctypes.c_int),
        ("dnum", ctypes.c_int),
        ("port_number", ctypes.c_int),
        ("port_numbers", ctypes.c_char * 64),
    ]


class AS_NETWORK_DEV_ATTR_S(ctypes.Structure):
    _fields_ = [
        ("ip_addr", ctypes.c_char * 64),
        ("port", ctypes.c_int),
        ("model", ctypes.c_int),
    ]


class AS_USB_WIN_DEV_ATTR_S(ctypes.Structure):
    _fields_ = [
        ("vid", ctypes.c_int),
        ("pid", ctypes.c_int),
        ("deviceID", ctypes.c_int),
        ("symbol_link", ctypes.c_char * WIN_BUFF_SIZE),
        ("location_path", ctypes.c_char * WIN_BUFF_SIZE),
        ("serialPort", ctypes.c_char * WIN_BUFF_SIZE),
    ]


class AS_CAM_ATTR_Union(ctypes.Union):
    _fields_ = [
        ("usbAttrs", AS_USB_DEV_ATTR_S),
        ("netAttrs", AS_NETWORK_DEV_ATTR_S),
        ("winAttrs", AS_USB_WIN_DEV_ATTR_S),
    ]


class AS_CAM_ATTR_S(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("attr", AS_CAM_ATTR_Union),
    ]


AS_Listener_Callback = ctypes.CFUNCTYPE(None, ctypes.POINTER(AS_CAM_ATTR_S), ctypes.c_void_p)
AS_CAM_StreamCallback = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(AS_SDK_Data_s), ctypes.c_void_p)


class AS_LISTENER_CALLBACK_S(ctypes.Structure):
    _fields_ = [
        ("onAttached", AS_Listener_Callback),
        ("onDetached", AS_Listener_Callback),
        ("privateData", ctypes.c_void_p),
    ]


class AS_CAM_Stream_Cb_s(ctypes.Structure):
    _fields_ = [
        ("callback", AS_CAM_StreamCallback),
        ("privateData", ctypes.c_void_p),
    ]


class HP60SDKCamera:
    def __init__(self, sdk_root, width=640, height=480, fps=10):
        self.sdk_root = Path(sdk_root)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.handle = ctypes.c_void_p()
        self.lock = threading.Lock()
        self.latest_rgb = None
        self.latest_depth = None
        self.latest_timestamp = 0.0
        self.last_frame_time = time.time()
        self.running = False
        self._opened = False
        self.open_failed = False
        self.last_error = ""
        self._load_sdk()

    def _load_sdk(self):
        lib_dir = self.sdk_root / "demo" / "windows" / "libs" / "lib" / "x86_64-win-msvc"
        dll_path = lib_dir / "AngstrongCameraSdk.dll"
        if not dll_path.exists():
            raise FileNotFoundError(f"SDK DLL not found: {dll_path}")

        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(lib_dir))

        self.dll = ctypes.CDLL(str(dll_path))

        self._fn_init = getattr(self.dll, "?AS_SDK_Init@@YAHXZ")
        self._fn_deinit = getattr(self.dll, "?AS_SDK_Deinit@@YAHXZ")
        self._fn_start_listener = getattr(self.dll, "?AS_SDK_StartListener@@YAHAEBUAS_LISTENER_CALLBACK@@W4AS_LISTENER_TYPE@@_N@Z")
        self._fn_stop_listener = getattr(self.dll, "?AS_SDK_StopListener@@YAHXZ")
        self._fn_create_handle = getattr(self.dll, "?AS_SDK_CreateCamHandle@@YAHAEAPEAXPEAUAS_CAM_ATTR@@@Z")
        self._fn_open_camera = getattr(self.dll, "?AS_SDK_OpenCamera@@YAHPEAXPEBD@Z")
        self._fn_register_stream = getattr(self.dll, "?AS_SDK_RegisterStreamCallback@@YAHPEAXPEAUSTREAM_CALLBACK_S@@@Z")
        self._fn_set_stream_param = getattr(self.dll, "?AS_SDK_SetStreamParam@@YAHPEAXW4MEDIA_TYPE_E@@PEBUSTREAM_PARAM_S@@@Z")
        self._fn_start_stream = getattr(self.dll, "?AS_SDK_StartStream@@YAHPEAXH@Z")
        self._fn_stop_stream = getattr(self.dll, "?AS_SDK_StopStream@@YAHPEAXH@Z")
        self._fn_close_camera = getattr(self.dll, "?AS_SDK_CloseCamera@@YAHPEAX@Z")
        self._fn_destroy_handle = getattr(self.dll, "?AS_SDK_DestoryCamHandle@@YAHPEAX@Z")

        self._listener_attached_cb = AS_Listener_Callback(self._on_attached)
        self._listener_detached_cb = AS_Listener_Callback(self._on_detached)
        self._listener_struct = AS_LISTENER_CALLBACK_S(
            self._listener_attached_cb,
            self._listener_detached_cb,
            None,
        )
        self._stream_cb = AS_CAM_StreamCallback(self._on_stream_frame)
        self._stream_struct = AS_CAM_Stream_Cb_s(self._stream_cb, None)

    def _config_path(self):
        return self.sdk_root / "demo" / "windows" / "configurationfiles" / "hp60c_v2_00_20230704_configEncrypt.json"

    def start(self):
        if self.running:
            return

        ret = self._fn_init()
        if ret != 0:
            raise RuntimeError(f"AS_SDK_Init failed: {ret}")

        ret = self._fn_start_listener(ctypes.byref(self._listener_struct), AS_LISTENNER_TYPE_USB, True)
        if ret != 0:
            self._fn_deinit()
            raise RuntimeError(f"AS_SDK_StartListener failed: {ret}")

        self.running = True

    def stop(self):
        if not self.running:
            return

        if self.handle.value:
            if self._opened:
                self._fn_stop_stream(self.handle, 0)
                self._fn_close_camera(self.handle)
            self._fn_destroy_handle(self.handle)
            self.handle = ctypes.c_void_p()

        self._fn_stop_listener()
        self._fn_deinit()
        self.running = False
        self._opened = False

    def get_latest_frames(self):
        with self.lock:
            rgb = None if self.latest_rgb is None else self.latest_rgb.copy()
            depth = None if self.latest_depth is None else self.latest_depth.copy()
        return rgb, depth

    def _on_attached(self, attr_ptr, _private_data):
        if self._opened:
            return

        ret = self._fn_create_handle(ctypes.byref(self.handle), attr_ptr)
        if ret != 0 or not self.handle.value:
            self.open_failed = True
            self.last_error = f"AS_SDK_CreateCamHandle failed: {ret}"
            return

        config_path = str(self._config_path()).encode("utf-8")
        ret = self._fn_open_camera(self.handle, config_path)
        if ret != 0:
            self.open_failed = True
            self.last_error = f"AS_SDK_OpenCamera failed: {ret}"
            self._fn_destroy_handle(self.handle)
            self.handle = ctypes.c_void_p()
            return

        depth_param = AS_STREAM_Param_s(self.width, self.height, self.fps)
        rgb_param = AS_STREAM_Param_s(self.width, self.height, self.fps)
        self._fn_set_stream_param(self.handle, AS_MEDIA_TYPE_DEPTH, ctypes.byref(depth_param))
        self._fn_set_stream_param(self.handle, AS_MEDIA_TYPE_RGB, ctypes.byref(rgb_param))

        ret = self._fn_register_stream(self.handle, ctypes.byref(self._stream_struct))
        if ret != 0:
            self.open_failed = True
            self.last_error = f"AS_SDK_RegisterStreamCallback failed: {ret}"
            self._fn_close_camera(self.handle)
            self._fn_destroy_handle(self.handle)
            self.handle = ctypes.c_void_p()
            return

        ret = self._fn_start_stream(self.handle, 0)
        if ret == 0:
            self._opened = True
            self.open_failed = False
            self.last_error = ""
        else:
            self.open_failed = True
            self.last_error = f"AS_SDK_StartStream failed: {ret}"
            self._fn_close_camera(self.handle)
            self._fn_destroy_handle(self.handle)
            self.handle = ctypes.c_void_p()

    def _on_detached(self, _attr_ptr, _private_data):
        with self.lock:
            self.latest_rgb = None
            self.latest_depth = None
            self.latest_timestamp = 0.0
        self._opened = False

    def _copy_rgb_frame(self, frame):
        if not frame.data or frame.width == 0 or frame.height == 0 or frame.size == 0:
            return None
        if frame.size != frame.width * frame.height * 3:
            return None

        array_type = ctypes.c_uint8 * frame.size
        src = ctypes.cast(frame.data, ctypes.POINTER(array_type)).contents
        rgb = np.frombuffer(src, dtype=np.uint8).copy()
        return rgb.reshape((frame.height, frame.width, 3))

    def _copy_mjpeg_frame(self, frame):
        if not frame.data or frame.width == 0 or frame.height == 0 or frame.size == 0:
            return None

        array_type = ctypes.c_uint8 * frame.size
        src = ctypes.cast(frame.data, ctypes.POINTER(array_type)).contents
        mjpeg = np.frombuffer(src, dtype=np.uint8).copy()
        image = cv2.imdecode(mjpeg, cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            return None
        return image

    def _copy_depth_frame(self, frame):
        if not frame.data or frame.width == 0 or frame.height == 0 or frame.size == 0:
            return None

        pixel_count = frame.width * frame.height
        if frame.size == pixel_count * 2:
            array_type = ctypes.c_uint16 * pixel_count
            src = ctypes.cast(frame.data, ctypes.POINTER(array_type)).contents
            return np.frombuffer(src, dtype=np.uint16).copy().reshape((frame.height, frame.width))
        if frame.size == pixel_count * 4:
            array_type = ctypes.c_float * pixel_count
            src = ctypes.cast(frame.data, ctypes.POINTER(array_type)).contents
            return np.frombuffer(src, dtype=np.float32).copy().reshape((frame.height, frame.width))
        return None

    def _on_stream_frame(self, _camera, data_ptr, _private_data):
        if not data_ptr:
            return

        data = data_ptr.contents
        rgb = self._copy_rgb_frame(data.rgbImg)
        if rgb is None:
            rgb = self._copy_mjpeg_frame(data.mjpegImg)
        depth = self._copy_depth_frame(data.depthImg)

        if rgb is None and depth is None:
            return

        with self.lock:
            if rgb is not None:
                self.latest_rgb = rgb
            if depth is not None:
                self.latest_depth = depth
            self.latest_timestamp = time.time()
            self.last_frame_time = self.latest_timestamp
