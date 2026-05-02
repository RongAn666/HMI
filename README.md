# 轴承故障智能诊断系统：完整前后端真实数据版

这个包包含：

- `src/`：React/Vite 前端，不包含 mock 数据，不会随机生成诊断结果。
- `backend/model_ws_server.py`：真实后端，MQTT 接收振动数据，调用模型推理，通过 WebSocket 推送给前端。
- `backend/runtime_config.json`：后端运行配置。
- `backend/requirements_backend.txt`：后端需要安装的 Python 包。

## 重要放置方式

前端工程可以单独运行，但后端必须放在你的算法工程根目录运行，因为后端需要导入：

```python
from utils.helpers import load_config
from models.fcnnbigruattentionl import FCNNBiGRUAttModel
```

推荐做法：

1. 把本包里的 `backend/` 文件夹复制到你的算法工程根目录。
2. 前端留在本包中运行。

算法工程最终结构示例：

```text
算法工程/
├─ checkpoints/
├─ configs/
├─ data/
├─ models/
├─ utils/
├─ online_monitor.py
├─ requirements.txt
└─ backend/
   ├─ model_ws_server.py
   ├─ runtime_config.json
   ├─ requirements_backend.txt
   └─ __init__.py
```

## 1. 启动 MQTT Broker

例如本机 Mosquitto：

```bash
mosquitto -v
```

默认后端连接：

```text
127.0.0.1:1883
sensor/bearing/vibration
```

## 2. 启动真实后端

在算法工程根目录运行：

```bash
pip install -r requirements.txt
pip install -r backend/requirements_backend.txt
python -m uvicorn backend.model_ws_server:app --host 0.0.0.0 --port 8000
```

启动后 WebSocket 地址为：

```text
ws://localhost:8000/ws
```

健康检查地址：

```text
http://localhost:8000/health
```

## 3. 启动数据发布程序

MQTT 输入格式：

```json
{"values": [0.12, -0.05, 0.03]}
```

如果你的算法工程里有 `sensor_publisher.py`，可以运行它：

```bash
python sensor_publisher.py
```

后端累计到 `1024` 个点后，会调用模型诊断并推送前端。

## 4. 启动前端

在本前端工程目录运行：

```bash
npm install
npm run dev
```

浏览器打开：

```text
http://localhost:5173
```

默认登录：

```text
admin / 123456
```

## 5. 前端连接地址

默认 `.env.example` 中配置：

```text
VITE_WS_URL=ws://localhost:8000/ws
```

如果后端地址变化，复制一份：

```bash
cp .env.example .env
```

然后修改 `.env`，重启前端。

## 6. 数据流

```text
传感器/发布程序 → MQTT Broker → backend/model_ws_server.py → WebSocket → React 前端
```

