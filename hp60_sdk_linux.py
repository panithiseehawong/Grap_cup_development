import ctypes
import platform
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np


if platform.system() != "Linux":
    raise ImportError("hp60_sdk_linux is only for Linux systems.")


LINUX_BUFF_SIZE = 64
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


class AS_POINTCLOUD_s(ctypes.Structure):
    _fields_ = [
        ("angle", ctypes.c_double),
        ("distance", ctypes.c_double),
        ("quality", ctypes.c_double),
    ]


class AS_SDK_Data_s(ctypes.Structure):
    # The C++ struct has a std::vector after these frame fields. We only read
    # the frame fields at the beginning of the struct, so this prefix is enough.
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
        ("symbol_link", ctypes.c_char * LINUX_BUFF_SIZE),
        ("location_path", ctypes.c_char * LINUX_BUFF_SIZE),
        ("serialPort", ctypes.c_char * LINUX_BUFF_SIZE),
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
        self._loaded_libs = []
        self._load_sdk()

    def _linux_root(self):
        return self.sdk_root / "demo" / "linux_ros" / "linux"

    def _lib_dir(self):
        machine = platform.machine().lower()
        if machine in ("aarch64", "arm64"):
            arch_dir = "aarch64-linux-gnu"
        elif machine.startswith("arm"):
            arch_dir = "arm-linux-gnueabihf"
        elif machine in ("x86_64", "amd64"):
            arch_dir = "x86_64-linux-gnu"
        else:
            raise RuntimeError(f"Unsupported Linux architecture: {machine}")

        return self._linux_root() / "libs" / "lib" / arch_dir

    def _load_shared_library(self, path):
        lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        self._loaded_libs.append(lib)
        return lib

    def _load_sdk(self):
        lib_dir = self._lib_dir()
        sdk_path = lib_dir / "libAngstrongCameraSdk.so"
        if not sdk_path.exists():
            raise FileNotFoundError(f"Linux SDK library not found: {sdk_path}")
        self._sdk_path = sdk_path

        # Preload local dependencies so libAngstrongCameraSdk.so can resolve
        # sibling libraries even when LD_LIBRARY_PATH is not already configured.
        for name in (
            "libasusb.so",
            "libasuvc.so",
            "libjpeg.so",
            "libturbojpeg.so",
            "libzmq.so",
            "libFilt.so",
            "libalg_kunlun.so",
            "libAngKondyorArith.so",
        ):
            path = lib_dir / name
            if path.exists():
                self._load_shared_library(path)

        self.dll = self._load_shared_library(sdk_path)

        self._fn_init = self._load_function("AS_SDK_Init", "_Z11AS_SDK_Initv")
        self._fn_deinit = self._load_function("AS_SDK_Deinit", "_Z13AS_SDK_Deinitv")
        self._fn_start_listener = self._load_function(
            "AS_SDK_StartListener",
            "_Z20AS_SDK_StartListenerRK22AS_LISTENER_CALLBACK_S18AS_LISTENER_TYPE_Eb",
        )
        self._fn_stop_listener = self._load_function("AS_SDK_StopListener", "_Z19AS_SDK_StopListenerv")
        self._fn_create_handle = self._load_function(
            "AS_SDK_CreateCamHandle",
            "_Z22AS_SDK_CreateCamHandleRPvP13AS_CAM_ATTR_S",
        )
        self._fn_open_camera = self._load_function("AS_SDK_OpenCamera", "_Z17AS_SDK_OpenCameraPvPKc")
        self._fn_register_stream = self._load_function(
            "AS_SDK_RegisterStreamCallback",
            "_Z29AS_SDK_RegisterStreamCallbackPvP18AS_CAM_Stream_Cb_s",
        )
        self._fn_set_stream_param = self._load_function(
            "AS_SDK_SetStreamParam",
            "_Z21AS_SDK_SetStreamParamPv15AS_MEDIA_TYPE_EPK17AS_STREAM_Param_s",
        )
        self._fn_start_stream = self._load_function("AS_SDK_StartStream", "_Z18AS_SDK_StartStreamPvi")
        self._fn_stop_stream = self._load_function("AS_SDK_StopStream", "_Z17AS_SDK_StopStreamPvi")
        self._fn_close_camera = self._load_function("AS_SDK_CloseCamera", "_Z18AS_SDK_CloseCameraPv")
        self._fn_destroy_handle = self._load_function(
            "AS_SDK_DestoryCamHandle",
            "_Z23AS_SDK_DestoryCamHandlePv",
        )

        self._set_function_signatures()

        self._listener_attached_cb = AS_Listener_Callback(self._on_attached)
        self._listener_detached_cb = AS_Listener_Callback(self._on_detached)
        self._listener_struct = AS_LISTENER_CALLBACK_S(
            self._listener_attached_cb,
            self._listener_detached_cb,
            None,
        )
        self._stream_cb = AS_CAM_StreamCallback(self._on_stream_frame)
        self._stream_struct = AS_CAM_Stream_Cb_s(self._stream_cb, None)

    def _load_function(self, plain_name, mangled_name):
        for name in (plain_name, mangled_name):
            try:
                return getattr(self.dll, name)
            except AttributeError:
                continue

        discovered_name = self._find_exported_symbol(plain_name)
        if discovered_name is not None:
            try:
                return getattr(self.dll, discovered_name)
            except AttributeError:
                pass

        raise AttributeError(f"Function not found in Linux SDK: {plain_name} / {mangled_name}")

    def _find_exported_symbol(self, plain_name):
        """
        Linux exports C++ symbols with compiler-specific mangled names. Discover
        the real symbol name from the shared library so the wrapper can work
        across SDK builds where the mangling differs slightly.
        """
        commands = [
            ["nm", "-D", "--defined-only", str(self._sdk_path)],
            ["readelf", "-Ws", str(self._sdk_path)],
        ]

        for command in commands:
            try:
                result = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
            except Exception:
                continue

            if result.returncode != 0:
                continue

            for line in result.stdout.splitlines():
                if plain_name not in line:
                    continue

                parts = line.split()
                if not parts:
                    continue

                symbol = parts[-1].split("@", 1)[0]
                if plain_name in symbol:
                    return symbol

        return None

    def _set_function_signatures(self):
        self._fn_init.argtypes = []
        self._fn_init.restype = ctypes.c_int
        self._fn_deinit.argtypes = []
        self._fn_deinit.restype = ctypes.c_int
        self._fn_start_listener.argtypes = [
            ctypes.POINTER(AS_LISTENER_CALLBACK_S),
            ctypes.c_int,
            ctypes.c_bool,
        ]
        self._fn_start_listener.restype = ctypes.c_int
        self._fn_stop_listener.argtypes = []
        self._fn_stop_listener.restype = ctypes.c_int
        self._fn_create_handle.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(AS_CAM_ATTR_S)]
        self._fn_create_handle.restype = ctypes.c_int
        self._fn_open_camera.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._fn_open_camera.restype = ctypes.c_int
        self._fn_register_stream.argtypes = [ctypes.c_void_p, ctypes.POINTER(AS_CAM_Stream_Cb_s)]
        self._fn_register_stream.restype = ctypes.c_int
        self._fn_set_stream_param.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(AS_STREAM_Param_s)]
        self._fn_set_stream_param.restype = ctypes.c_int
        self._fn_start_stream.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._fn_start_stream.restype = ctypes.c_int
        self._fn_stop_stream.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._fn_stop_stream.restype = ctypes.c_int
        self._fn_close_camera.argtypes = [ctypes.c_void_p]
        self._fn_close_camera.restype = ctypes.c_int
        self._fn_destroy_handle.argtypes = [ctypes.c_void_p]
        self._fn_destroy_handle.restype = ctypes.c_int

    def _config_path(self):
        return self._linux_root() / "configurationfiles" / "hp60c_v2_00_20230704_configEncrypt.json"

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
