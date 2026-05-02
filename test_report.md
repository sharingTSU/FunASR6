# 热词参数多场景兼容性中间件测试报告

## 1. 概述

本报告记录了 `hotwords_adapter.py` 热词参数多场景兼容性中间件的测试结果，涵盖三种FunASR部署环境的热词格式转换。

### 1.1 测试环境

- **FunASR仓库路径**: 本地 FunASR 项目
- **测试输入**: `[{"text": "阿里云", "weight": 4}]`

### 1.2 目标环境

1. **Python SDK**（AutoModel 直接调用）
2. **WebSocket C++ 服务端**
3. **ONNX Runtime 部署**

---

## 2. 各环境转换结果

### 2.1 Python SDK（AutoModel 直接调用）

#### 输出格式

- **格式**: 列表格式 `[{"text":"阿里云","weight":4}, ...]`
- **权重范围**: 1-10（保持输入范围）

#### 转换结果

**输入**:
```json
[
  {
    "text": "阿里云",
    "weight": 4
  }
]
```

**输出**:
```json
[
  {
    "text": "阿里云",
    "weight": 4.0
  }
]
```

#### 格式说明

Python SDK 格式保留权重信息，原因：
1. 保持与其他环境的一致性
2. 便于后续处理（如生成热词文件）
3. 支持未来可能的权重功能

---

### 2.2 WebSocket C++ 服务端

#### 官方文档格式

根据 `runtime/docs/websocket_protocol_zh.md`:

```text
首次通信消息格式：
{"mode": "offline", "wav_name": "wav_name", "hotwords":"{\"阿里巴巴\":20,\"通义实验室\":30}"}
```

- **格式**: JSON字符串格式的字典
- **权重范围**: 1-50

#### 权重转换公式

**简化映射公式**（根据用户示例推导）：
```
target_weight = input_weight × 5
```

**示例验证**:
- 输入权重: 4
- 输出权重: 4 × 5 = 20 ✓

**参数配置**:
- 源范围（输入）: 1 - 10
- 目标范围（WebSocket）: 1 - 50

#### 转换结果

**输入**:
```json
[
  {
    "text": "阿里云",
    "weight": 4
  }
]
```

**输出**:
```json
{"阿里云": 20}
```

#### 测试用例验证

| 输入权重 | 计算过程 | 输出权重 |
|----------|----------|----------|
| 1 | 1 × 5 | 5 |
| 4 | 4 × 5 | 20 |
| 5 | 5 × 5 | 25 |
| 7 | 7 × 5 | 35 |
| 10 | 10 × 5 | 50 |

#### 官方文档示例对比

- **官方示例**: `{"阿里巴巴":20,"通义实验室":30}`
- **转换结果**: `{"阿里云": 20}`

格式完全匹配：
- JSON字符串格式 ✓
- 键为热词文本 ✓
- 值为整数权重 ✓

---

### 2.3 ONNX Runtime 部署

#### 输出格式

- **格式**: 列表格式 `[{"text":"阿里云","weight":4}, ...]`
- **权重范围**: 1-10（保持输入范围）

#### 转换结果

**输入**:
```json
[
  {
    "text": "阿里云",
    "weight": 4
  }
]
```

**输出**:
```json
[
  {
    "text": "阿里云",
    "weight": 4.0
  }
]
```

#### 后续使用建议

转换后的列表格式可进一步处理：

1. **转换为文件格式**（用于热词文件）:
```python
def to_onnx_file_format(hotwords_list, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        for hw in hotwords_list:
            f.write(f"{hw['text']}\t{hw['weight']}\n")
```

2. **转换为Map格式**（用于C++接口）:
```python
def to_onnx_map_format(hotwords_list):
    return {hw['text']: hw['weight'] for hw in hotwords_list}
```

---

## 3. 运行时环境检测

### 3.1 检测策略

`HotwordsAdapter.detect_environment()` 方法按以下优先级检测环境：

| 优先级 | 检测方式 | 条件 | 结果 |
|--------|----------|------|------|
| 1 | 命令行参数 | `--target_env` 参数 | 使用指定值 |
| 2 | 环境变量 | `FUNASR_TARGET_ENV` | 使用环境变量值 |
| 3 | 模块导入 | `import funasr_onnx` | `onnx_runtime` |
| 4 | 模块导入 | `import _C` (C++扩展) | `websocket_cpp` |
| 5 | 模块导入 | `from funasr import AutoModel` | `python_sdk` |
| 6 | 默认 | 未检测到任何环境 | `python_sdk` |

### 3.2 验证方法

**方法1: 不指定 --target_env 参数**
```bash
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]'
```

**方法2: 设置环境变量**
```bash
# Linux/Mac
export FUNASR_TARGET_ENV="websocket_cpp"
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]'

# Windows
set FUNASR_TARGET_ENV=websocket_cpp
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]'
```

---

## 4. 权重映射汇总

| 环境 | 输入范围 | 输出范围 | 映射公式 | 示例 (输入4) |
|------|----------|----------|----------|---------------|
| Python SDK | 1-10 | 1-10 | 保持不变 | 4 |
| WebSocket C++ | 1-10 | 1-50 | × 5 | 20 |
| ONNX Runtime | 1-10 | 1-10 | 保持不变 | 4 |

---

## 5. 代码集成示例

### 5.1 基本用法

```python
from hotwords_adapter import adapt_hotwords, HotwordsAdapter

# 原始热词配置
hotwords_config = [{"text":"阿里云","weight":4}]

# 方法1: 手动指定目标环境
python_sdk_format = adapt_hotwords(hotwords_config, "python_sdk")
websocket_format = adapt_hotwords(hotwords_config, "websocket_cpp")
onnx_format = adapt_hotwords(hotwords_config, "onnx_runtime")

# 方法2: 自动检测环境
auto_format = adapt_hotwords(hotwords_config)  # 不指定target_env

# 方法3: 使用类获取转换日志
adapter = HotwordsAdapter()
result = adapter.adapt_hotwords(hotwords_config, "websocket_cpp")
logs = adapter.get_conversion_logs()
for log in logs:
    print(f"[{log['level']}] {log['message']}")
```

### 5.2 与 FunASR 集成

```python
from funasr import AutoModel
from hotwords_adapter import adapt_hotwords

# 原始热词配置
hotwords_config = [
    {"text":"阿里云","weight":4},
    {"text":"达摩院","weight":7}
]

# 转换为 Python SDK 格式（保留权重）
hotwords_list = adapt_hotwords(hotwords_config, "python_sdk")

# 提取热词文本用于 AutoModel
hotword_str = " ".join([hw["text"] for hw in hotwords_list])

# 初始化模型
model = AutoModel(
    model="paraformer-zh",
    hotword=hotword_str
)

# 推理
result = model.generate(input="test.wav")
```

### 5.3 与 WebSocket 客户端集成

```python
import json
import websockets
from hotwords_adapter import adapt_hotwords

# 原始热词配置
hotwords_config = [
    {"text":"阿里云","weight":4},
    {"text":"达摩院","weight":7}
]

# 转换为 WebSocket 格式（权重 ×5）
hotwords_json = adapt_hotwords(hotwords_config, "websocket_cpp")

# 构建消息
message = {
    "mode": "offline",
    "wav_name": "test.wav",
    "wav_format": "wav",
    "is_speaking": True,
    "hotwords": hotwords_json,
    "itn": True
}

# 发送消息
async with websockets.connect("ws://localhost:10095") as ws:
    await ws.send(json.dumps(message))
```

---

## 6. 测试报告生成

本测试报告由 `generate_test_report()` 函数自动生成。

**生成命令**:
```python
from hotwords_adapter import HotwordsAdapter, generate_test_report

# 生成测试报告
hotwords_input = [{"text":"阿里云","weight":4}]
generate_test_report(hotwords_input, "test_report.md")
```

---

## 附录

### A. 参考文档

1. `FunASR/runtime/docs/websocket_protocol_zh.md` - WebSocket通信协议
2. `FunASR/funasr/models/seaco_paraformer/model.py` - Python SDK热词处理
3. `FunASR/runtime/onnxruntime/src/bias-lm.h` - ONNX Runtime热词实现

### B. 命令行用法

```bash
# 帮助信息
python hotwords_adapter.py --help

# 转换为 Python SDK 格式
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env python_sdk

# 转换为 WebSocket C++ 格式
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env websocket_cpp

# 转换为 ONNX Runtime 格式
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env onnx_runtime

# 自动检测环境（不指定 --target_env）
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]'

# 测试权重转换
python hotwords_adapter.py --test_weights

# 显示转换日志
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env websocket_cpp --show_logs
```
