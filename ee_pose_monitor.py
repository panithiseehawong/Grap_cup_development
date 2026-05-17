import json
import math
import time

try:
    import websocket
except Exception:
    websocket = None


WS_URL = "ws://10.9.139.118:9090"
EE_POSE_TOPIC = "/ee_pose"
ROS_MESSAGE_TYPE = "geometry_msgs/msg/Pose"


def quaternion_to_euler_deg(qx, qy, qz, qw):
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return (
        math.degrees(roll),
        math.degrees(pitch),
        math.degrees(yaw),
    )


class EEPoseMonitor:
    def __init__(self, ws_url, topic):
        self.ws_url = ws_url
        self.topic = topic
        self.connected = False
        self.last_print_time = 0.0

    def _on_open(self, ws):
        self.connected = True
        subscribe_msg = {
            "op": "subscribe",
            "topic": self.topic,
            "type": ROS_MESSAGE_TYPE,
        }
        ws.send(json.dumps(subscribe_msg))
        print(f"Subscribed to {self.topic} at {self.ws_url}")

    def _on_message(self, _ws, message):
        try:
            payload = json.loads(message)
        except Exception:
            return

        if payload.get("topic") != self.topic:
            return

        pose_msg = payload.get("msg", {})
        position = pose_msg.get("position", {})
        orientation = pose_msg.get("orientation", {})

        x = float(position.get("x", 0.0))
        y = float(position.get("y", 0.0))
        z = float(position.get("z", 0.0))
        qx = float(orientation.get("x", 0.0))
        qy = float(orientation.get("y", 0.0))
        qz = float(orientation.get("z", 0.0))
        qw = float(orientation.get("w", 1.0))

        roll_deg, pitch_deg, yaw_deg = quaternion_to_euler_deg(qx, qy, qz, qw)
        yaw_deg_360 = yaw_deg % 360.0

        now = time.time()
        dt_ms = 0.0 if self.last_print_time == 0.0 else (now - self.last_print_time) * 1000.0
        self.last_print_time = now

        print(
            f"[{time.strftime('%H:%M:%S')}] "
            f"pos=({x:.3f}, {y:.3f}, {z:.3f}) "
            f"quat=({qx:.5f}, {qy:.5f}, {qz:.5f}, {qw:.5f}) "
            f"rpy_deg=({roll_deg:.2f}, {pitch_deg:.2f}, {yaw_deg:.2f}) "
            f"yaw_360={yaw_deg_360:.2f} "
            f"dt_ms={dt_ms:.1f}"
        )

    def _on_close(self, _ws, *args):
        self.connected = False
        print("Disconnected from rosbridge.")

    def _on_error(self, _ws, error):
        self.connected = False
        print("WebSocket error:", error)

    def run(self):
        while True:
            try:
                ws = websocket.WebSocketApp(
                    self.ws_url,
                    on_open=self._on_open,
                    on_message=self._on_message,
                    on_close=self._on_close,
                    on_error=self._on_error,
                )
                ws.run_forever()
            except KeyboardInterrupt:
                print("Stopped by user.")
                break
            except Exception as exc:
                print("Reconnect after error:", exc)

            time.sleep(2.0)


def main():
    if websocket is None:
        print("websocket-client is not installed.")
        return

    monitor = EEPoseMonitor(WS_URL, EE_POSE_TOPIC)
    monitor.run()


if __name__ == "__main__":
    main()
