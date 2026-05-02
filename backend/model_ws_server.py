"""
真实模型 MQTT -> WebSocket 后端
--------------------------------
用于和 bearing-diagnosis-industrial-ui 前端直接对接。

默认前端连接地址：ws://localhost:8000/ws
数据来源：MQTT topic sensor/bearing/vibration
输入格式：{"values": [0.1, -0.2, ...]}

放置位置：算法工程根目录/backend/model_ws_server.py
启动位置：算法工程根目录
启动命令：python -m uvicorn backend.model_ws_server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import paho.mqtt.client as mqtt
import torch
import torch.nn.functional as F
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from scipy import stats

from utils.helpers import load_config
from models.fcnnbigruattentionl import FCNNBiGRUAttModel

try:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
except Exception:  # sklearn 未安装时，后端仍可工作，只是不输出真实 t-SNE
    PCA = None
    TSNE = None


# ==========================================================
# 1. 默认配置
# ==========================================================
BASE_DIR = Path.cwd()
RUNTIME_CONFIG_PATH = os.getenv("BEARING_BACKEND_CONFIG", "backend/runtime_config.json")

LABEL_MAPPING = {
    0: "正常 (Normal)",
    1: "内圈故障 0.007",
    2: "滚动体故障 0.007",
    3: "外圈故障 0.007",
    4: "内圈故障 0.014",
    5: "滚动体故障 0.014",
    6: "外圈故障 0.014",
    7: "内圈故障 0.021",
    8: "滚动体故障 0.021",
    9: "外圈故障 0.021",
}

DEFAULT_RUNTIME_CONFIG: Dict[str, Any] = {
    "model": {
        "config_path": "configs/config.yaml",
        "checkpoint_filename": "checkpoint.pth",
        "device": "auto",
    },
    "mqtt": {
        "broker_ip": "127.0.0.1",
        "port": 1883,
        "topic_sub": "sensor/bearing/vibration",
        "client_id": "Bearing_Edge_AI_Backend",
        "keepalive": 60,
    },
    "stream": {
        "time_steps": 1024,
        "sample_rate": 12000,
        "global_min": -8,
        "global_max": 8,
        "consume_mode": "non_overlap",  # non_overlap：每 1024 点诊断一次；overlap：可配 stride
        "stride": 512,
    },
    "diagnosis": {
        "result_mode": "raw",  # raw / stable_lock
        "lock_after_windows": 3,
        "confidence_threshold": 0.0,
    },
    "visualization": {
        "enable_tsne": True,
        "tsne_max_points": 160,
        "tsne_min_points": 5,
    },
}


def load_runtime_config() -> Dict[str, Any]:
    config = json.loads(json.dumps(DEFAULT_RUNTIME_CONFIG))
    path = BASE_DIR / RUNTIME_CONFIG_PATH
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            user_config = json.load(f)
        deep_update(config, user_config)
    return config


def deep_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


RUNTIME = load_runtime_config()


# ==========================================================
# 2. 全局运行状态
# ==========================================================
app = FastAPI(title="Bearing Fault Diagnosis Real Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

connected_clients: set[asyncio.Queue[str]] = set()
latest_payload_json: Optional[str] = None
main_loop: Optional[asyncio.AbstractEventLoop] = None

model: Optional[torch.nn.Module] = None
device: Optional[torch.device] = None
mqtt_client: Optional[mqtt.Client] = None

# MQTT 到模型的原始数据缓存
data_buffer: List[float] = []
global_point_count = 0

# t-SNE / 稳定诊断缓存
latent_history: deque = deque(maxlen=int(RUNTIME["visualization"].get("tsne_max_points", 160)))
pred_history: deque = deque(maxlen=max(3, int(RUNTIME["diagnosis"].get("lock_after_windows", 3))))
locked_class: Optional[int] = None


# ==========================================================
# 3. 工具函数
# ==========================================================
def static_normalize(data_chunk: np.ndarray) -> np.ndarray:
    global_min = float(RUNTIME["stream"].get("global_min", -8))
    global_max = float(RUNTIME["stream"].get("global_max", 8))
    data_chunk = np.clip(data_chunk, global_min, global_max)
    return (data_chunk - global_min) / (global_max - global_min)


def safe_float_list(values: Any) -> List[float]:
    if values is None:
        return []
    if isinstance(values, np.ndarray):
        values = values.reshape(-1).tolist()
    if torch.is_tensor(values):
        values = values.detach().cpu().reshape(-1).tolist()
    if not isinstance(values, list):
        values = list(values)
    output = []
    for v in values:
        try:
            output.append(float(v))
        except Exception:
            pass
    return output


def tensor_to_list(x: Any) -> List[float]:
    if torch.is_tensor(x):
        x = x.detach().cpu().reshape(-1).numpy()
    elif isinstance(x, np.ndarray):
        x = x.reshape(-1)
    else:
        x = np.array(x).reshape(-1)
    return [float(v) for v in x.tolist()]


def choose_output_class(raw_class: int, confidence: float) -> int:
    """可选稳定策略：raw 原样输出；stable_lock 锁定本次诊断主类别。"""
    global locked_class
    mode = str(RUNTIME["diagnosis"].get("result_mode", "raw")).lower()
    if mode != "stable_lock":
        return raw_class

    threshold = float(RUNTIME["diagnosis"].get("confidence_threshold", 0.0))
    if confidence < threshold:
        return raw_class

    pred_history.append(raw_class)
    lock_after = int(RUNTIME["diagnosis"].get("lock_after_windows", 3))
    if locked_class is None and len(pred_history) >= lock_after:
        locked_class = Counter(pred_history).most_common(1)[0][0]
        print(f"🔒 诊断结果已锁定为：{LABEL_MAPPING.get(locked_class, locked_class)}")
    return locked_class if locked_class is not None else raw_class


def build_tsne_points(current_latent: List[float], current_class: int) -> List[Dict[str, Any]]:
    """根据累计 latent_vector 生成给前端直接绘制的 visualization.tsne_points。"""
    if not RUNTIME["visualization"].get("enable_tsne", True):
        return []
    if not current_latent:
        return []

    latent_history.append({
        "vector": current_latent,
        "labelIndex": int(current_class),
        "label": LABEL_MAPPING.get(int(current_class), str(current_class)),
        "timestamp_ms": int(time.time() * 1000),
    })

    min_points = int(RUNTIME["visualization"].get("tsne_min_points", 5))
    if len(latent_history) < min_points:
        # 点数太少时不伪造 t-SNE，避免前端显示假的分布
        return []

    vectors = np.array([item["vector"] for item in latent_history], dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] < min_points:
        return []

    # 去除非法数值，防止 TSNE 报错
    vectors = np.nan_to_num(vectors, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        if TSNE is not None and vectors.shape[0] >= min_points:
            perplexity = max(2, min(30, vectors.shape[0] - 1))
            xy = TSNE(
                n_components=2,
                perplexity=perplexity,
                learning_rate="auto",
                init="pca" if vectors.shape[0] > 3 and vectors.shape[1] > 1 else "random",
                random_state=42,
            ).fit_transform(vectors)
        elif PCA is not None and vectors.shape[1] >= 2:
            xy = PCA(n_components=2).fit_transform(vectors)
        else:
            # 没有 sklearn 时，只能返回空；不做随机假点
            return []
    except Exception as exc:
        print(f"⚠️ t-SNE 计算失败，当前帧不输出 t-SNE：{exc}")
        return []

    points = []
    last_index = len(latent_history) - 1
    for idx, item in enumerate(latent_history):
        points.append({
            "x": round(float(xy[idx, 0]), 4),
            "y": round(float(xy[idx, 1]), 4),
            "label": item["label"],
            "labelIndex": int(item["labelIndex"]),
            "type": "current" if idx == last_index else "history",
            "timestamp_ms": int(item["timestamp_ms"]),
        })
    return points


def publish_to_websockets(payload_json: str) -> None:
    """从 MQTT 线程安全推送到 FastAPI/WebSocket 事件循环。"""
    global latest_payload_json
    latest_payload_json = payload_json

    if main_loop is None or not main_loop.is_running():
        return

    def _enqueue() -> None:
        dead_queues = []
        for queue in connected_clients:
            try:
                if queue.full():
                    # 前端太慢时丢掉旧帧，只保留最新帧，避免延迟越积越大
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                queue.put_nowait(payload_json)
            except Exception:
                dead_queues.append(queue)
        for queue in dead_queues:
            connected_clients.discard(queue)

    main_loop.call_soon_threadsafe(_enqueue)


# ==========================================================
# 4. 模型加载与推理
# ==========================================================
def load_ai_model() -> None:
    global model, device
    print("⏳ 正在初始化 AI 诊断引擎...")

    config_path = str(RUNTIME["model"].get("config_path", "configs/config.yaml"))
    config = load_config(config_path)

    device_config = str(RUNTIME["model"].get("device", "auto")).lower()
    if device_config == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_config)

    model = FCNNBiGRUAttModel(
        config["model"]["input_dim"],
        config["model"]["timeconv_arch"],
        config["model"]["frequencyconv_arch"],
        config["model"]["bigru_hidden_layer_sizes"],
        config["model"]["attention_dim"],
        config["model"]["num_classes"],
        config["model"]["dropout_rate"],
    )

    checkpoint_filename = str(RUNTIME["model"].get("checkpoint_filename", "checkpoint.pth"))
    checkpoint_path = os.path.join(config["training"]["best_model_path"], checkpoint_filename)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.output_vis_data = True
    model.eval()

    print(f"✅ AI 模型加载完毕：{checkpoint_path}")
    print(f"🧠 推理设备：{device}")


def run_diagnosis(raw_frame: np.ndarray, start_idx: int, end_idx: int) -> None:
    if model is None or device is None:
        print("❌ 模型尚未初始化，跳过当前帧。")
        return

    t0 = time.time()
    time_steps = int(RUNTIME["stream"].get("time_steps", 1024))
    sample_rate = float(RUNTIME["stream"].get("sample_rate", 12000))

    raw_frame = np.asarray(raw_frame, dtype=np.float32).reshape(-1)
    if raw_frame.shape[0] != time_steps:
        print(f"⚠️ 当前窗口长度 {raw_frame.shape[0]} 与 time_steps={time_steps} 不一致，已跳过。")
        return

    frame_norm = static_normalize(raw_frame)
    input_tensor = torch.tensor(frame_norm, dtype=torch.float32).unsqueeze(0).to(device)

    try:
        with torch.no_grad():
            logits, time_weights, freq_weights, fusion_z = model(input_tensor)
            probabilities = F.softmax(logits, dim=1).squeeze()

        raw_predicted_class = int(torch.argmax(probabilities).item())
        max_prob = float(probabilities[raw_predicted_class].item())
        output_class = choose_output_class(raw_predicted_class, max_prob)

        fft_magnitude = np.abs(np.fft.rfft(raw_frame))
        freq_bins = np.fft.rfftfreq(time_steps, d=1.0 / sample_rate)

        rms = float(np.sqrt(np.mean(raw_frame ** 2)))
        kurtosis = float(stats.kurtosis(raw_frame))
        inference_time = (time.time() - t0) * 1000.0

        probs = [round(float(p), 4) for p in probabilities.detach().cpu().reshape(-1).tolist()]
        latent_vector = tensor_to_list(fusion_z)
        tsne_points = build_tsne_points(latent_vector, output_class)

        gui_payload: Dict[str, Any] = {
            "system": {
                "timestamp_ms": int(time.time() * 1000),
                "inference_time_ms": round(float(inference_time), 2),
                "data_window": [int(start_idx), int(end_idx)],
                "backend": "mqtt_real_model",
            },
            "signals": {
                "time_wave": [round(float(v), 6) for v in raw_frame.tolist()],
                "freq_x": [round(float(v), 4) for v in freq_bins.tolist()],
                "freq_y": [round(float(v), 6) for v in fft_magnitude.tolist()],
            },
            "diagnosis": {
                "status_code": int(output_class),
                "status_text": LABEL_MAPPING.get(int(output_class), str(output_class)),
                "confidence": round(float(max_prob), 4),
                "all_probs": probs,
                "raw_status_code": int(raw_predicted_class),
                "raw_status_text": LABEL_MAPPING.get(int(raw_predicted_class), str(raw_predicted_class)),
            },
            "xai_features": {
                "fusion_ratio": round(float(np.mean(latent_vector)) if latent_vector else 0.0, 4),
                "time_attention": [round(v, 6) for v in tensor_to_list(time_weights)],
                "freq_attention": [round(v, 6) for v in tensor_to_list(freq_weights)],
                "latent_vector": [round(v, 6) for v in latent_vector],
            },
            "health_indicators": {
                "rms": round(rms, 4),
                "kurtosis": round(kurtosis, 4),
            },
            "visualization": {
                "tsne_points": tsne_points,
            },
        }

        payload_json = json.dumps(gui_payload, ensure_ascii=False)
        publish_to_websockets(payload_json)

        print(
            f"🎯 [推流成功] 窗口 [{start_idx}~{end_idx}] | "
            f"{LABEL_MAPPING.get(output_class, output_class)} | "
            f"置信度 {max_prob * 100:.2f}% | 延迟 {inference_time:.2f}ms | "
            f"前端连接 {len(connected_clients)}"
        )
    except Exception as exc:
        print(f"❌ 模型推理异常：{exc}")


# ==========================================================
# 5. MQTT 接收
# ==========================================================
def on_mqtt_connect(client: mqtt.Client, userdata: Any, flags: Any, reason_code: Any, properties: Any = None) -> None:
    topic = str(RUNTIME["mqtt"].get("topic_sub", "sensor/bearing/vibration"))
    print(f"📡 MQTT 已连接，订阅原始传感器输入通道：{topic}")
    client.subscribe(topic)


def on_mqtt_disconnect(client: mqtt.Client, userdata: Any, reason_code: Any, properties: Any = None) -> None:
    print(f"⚠️ MQTT 连接断开：{reason_code}")


def on_mqtt_message(client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
    global data_buffer, global_point_count
    try:
        payload = json.loads(msg.payload.decode("utf-8"))
        values = payload.get("values", payload if isinstance(payload, list) else [])
        values = safe_float_list(values)
        if not values:
            return

        data_buffer.extend(values)
        time_steps = int(RUNTIME["stream"].get("time_steps", 1024))
        consume_mode = str(RUNTIME["stream"].get("consume_mode", "non_overlap")).lower()
        stride = int(RUNTIME["stream"].get("stride", time_steps))
        if consume_mode == "non_overlap":
            stride = time_steps

        while len(data_buffer) >= time_steps:
            current_window = np.asarray(data_buffer[:time_steps], dtype=np.float32)
            start_idx = global_point_count
            end_idx = global_point_count + time_steps
            run_diagnosis(current_window, start_idx, end_idx)

            # 数据溯源索引按真实消费点数推进
            data_buffer = data_buffer[stride:]
            global_point_count += stride

    except Exception as exc:
        print(f"❌ MQTT 数据解析异常：{exc}")


def start_mqtt_client() -> None:
    global mqtt_client
    broker_ip = str(RUNTIME["mqtt"].get("broker_ip", "127.0.0.1"))
    port = int(RUNTIME["mqtt"].get("port", 1883))
    client_id = str(RUNTIME["mqtt"].get("client_id", "Bearing_Edge_AI_Backend"))
    keepalive = int(RUNTIME["mqtt"].get("keepalive", 60))

    try:
        mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    except Exception:
        # 兼容旧版 paho-mqtt
        mqtt_client = mqtt.Client(client_id=client_id)

    mqtt_client.on_connect = on_mqtt_connect
    mqtt_client.on_disconnect = on_mqtt_disconnect
    mqtt_client.on_message = on_mqtt_message

    print(f"🔌 正在连接 MQTT Broker：{broker_ip}:{port}")
    mqtt_client.connect(broker_ip, port, keepalive)
    mqtt_client.loop_start()


# ==========================================================
# 6. FastAPI / WebSocket 接口
# ==========================================================
@app.on_event("startup")
async def on_startup() -> None:
    global main_loop
    main_loop = asyncio.get_running_loop()
    load_ai_model()
    start_mqtt_client()
    print("🚀 WebSocket 可视化接口已启动：ws://127.0.0.1:8000/ws")


@app.on_event("shutdown")
async def on_shutdown() -> None:
    if mqtt_client is not None:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
    print("🛑 后端已关闭。")


@app.get("/")
async def root() -> Dict[str, Any]:
    return {
        "name": "Bearing Fault Diagnosis Real Backend",
        "ws": "ws://localhost:8000/ws",
        "mqtt_topic": RUNTIME["mqtt"].get("topic_sub"),
        "status": "running",
    }


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "model_loaded": model is not None,
        "device": str(device),
        "mqtt_connected": bool(mqtt_client and mqtt_client.is_connected()),
        "ws_clients": len(connected_clients),
        "buffer_points": len(data_buffer),
        "latest_payload": latest_payload_json is not None,
        "result_mode": RUNTIME["diagnosis"].get("result_mode"),
    }


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=1)
    connected_clients.add(queue)
    print(f"🌐 前端已连接：当前连接数 {len(connected_clients)}")

    try:
        # 新前端连接时，先发送最近一帧，避免页面空等
        if latest_payload_json:
            await websocket.send_text(latest_payload_json)

        while True:
            payload_json = await queue.get()
            await websocket.send_text(payload_json)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print(f"⚠️ WebSocket 连接异常：{exc}")
    finally:
        connected_clients.discard(queue)
        print(f"🌐 前端已断开：当前连接数 {len(connected_clients)}")
