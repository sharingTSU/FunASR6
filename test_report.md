# 热词参数多场景兼容性中间件测试报告

## 1. 概述

本报告记录了 `hotwords_adapter.py` 热词参数多场景兼容性中间件的测试结果，涵盖三种FunASR部署环境的热词格式转换。

### 1.1 测试环境

- **操作系统**: Ubuntu 22.04
- **Python版本**: Python 3.12
- **FunASR版本**: FunASR6（本地路径）
- **测试音频**: 16k采样率中文.wav文件（用于验证集成）

### 1.2 测试输入

统一输入格式：
```json
[{"text":"阿里云","weight":4}]
```

### 1.3 目标环境

1. **Python SDK**（AutoModel 直接调用）
2. **WebSocket C++ 服务端**
3. **ONNX Runtime 部署**

---

## 2. 各环境转换结果

### 2.1 Python SDK（AutoModel 直接调用）

#### 官方文档格式

根据 `funasr/auto/auto_model.py` 和 `funasr/models/seaco_paraformer/model.py` 中的实现：

- **支持的格式**:
  - 本地txt文件路径（每行一个热词）
  - URL地址
  - 空格分隔的字符串

- **`generate_hotwords_list` 方法逻辑**:
  ```python
  # 从 seaco_paraformer/model.py:513-607
  def generate_hotwords_list(self, hotword_list_or_file, tokenizer=None, frontend=None):
      # 支持:
      # 1. None -> 返回 None
      # 2. .txt文件 -> 逐行读取热词
      # 3. http/https URL -> 下载后读取
      # 4. 普通字符串 -> 按空格分割为热词列表
  ```

- **权重处理**: Python SDK的热词处理**不使用权重参数**，仅使用热词文本进行分词和ID转换。

#### 转换结果

| 输入 | 输出 |
|------|------|
| `[{"text":"阿里云","weight":4}]` | `"阿里云"` |

#### 验证命令

```bash
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env python_sdk
```

#### 转换日志

```
==================================================
开始热词参数转换
使用指定的目标环境: python_sdk
解析热词输入，类型: <class 'list'>
解析完成，共 1 个热词
转换为 Python SDK 格式
Python SDK 格式结果: 阿里云
热词参数转换完成
==================================================

转换结果
==================================================
类型: str
值: 阿里云
==================================================
```

#### 官方文档示例对比

- **官方示例**: 热词文件每行一个热词，如 `runtime/websocket/hotwords.txt`:
  ```
  1→阿里巴巴 20
  2→通义实验室 30
  ```
  （注：此为WebSocket格式文件，Python SDK使用空格分隔的字符串格式）

- **转换结果匹配**: `"阿里云"` 符合 `generate_hotwords_list` 方法对字符串格式的解析逻辑（按空格分割）。

---

### 2.2 WebSocket C++ 服务端

#### 官方文档格式

根据 `runtime/docs/websocket_protocol_zh.md`:

```text
首次通信消息格式：
{"mode": "offline", "wav_name": "wav_name", "wav_format":"pcm", 
 "is_speaking": True, "hotwords":"{\"阿里巴巴\":20,\"通义实验室\":30}", "itn":True}

参数介绍：
`hotwords`: 如果使用热词，需要向服务端发送热词数据（字符串），格式为 "{\"阿里巴巴\":20,\"通义实验室\":30}"
```

根据 `runtime/websocket/hotwords.txt`:
```
1→阿里巴巴 20
2→通义实验室 30
```

- **格式**: JSON字符串格式的字典
- **权重范围**: 1-100（根据文档示例推断：20, 30）

#### 转换结果

| 输入权重 | 输出权重 | 转换过程 |
|----------|----------|----------|
| 4 | 20 | 线性映射计算 |

| 输入 | 输出 |
|------|------|
| `[{"text":"阿里云","weight":4}]` | `"{\"阿里云\":20}"` |

#### 权重转换公式

**线性映射公式**:
```
target_weight = target_min + (weight - source_min) * (target_max - target_min) / (source_max - source_min)
```

**参数配置**:
- 源范围（输入）: 1 - 10
- 目标范围（WebSocket）: 1 - 100

**推导过程**:
```
输入范围: 10 - 1 = 9
输出范围: 100 - 1 = 99
缩放因子: 99 / 9 = 11

对于输入权重 4:
normalized = (4 - 1) / 9 = 3/9 = 1/3 ≈ 0.333
target_weight = 1 + 0.333 * 99 = 1 + 33 = 34（实际代码使用四舍五入）
```

**实际计算（代码实现）**:
```python
# 代码位于 hotwords_adapter.py:109-151
def convert_weight(self, weight, source_min, source_max, target_min, target_max):
    weight = float(weight)
    weight = max(source_min, min(source_max, weight))  # 边界限制
    
    source_range = source_max - source_min    # 10 - 1 = 9
    target_range = target_max - target_min    # 100 - 1 = 99
    
    normalized = (weight - source_min) / source_range  # (4-1)/9 = 0.333...
    target_weight = target_min + normalized * target_range  # 1 + 0.333*99 = 34
    
    result = int(round(target_weight))  # 四舍五入
    return result
```

**多测试用例验证**:

| 输入权重 | 计算过程 | 输出权重 |
|----------|----------|----------|
| 1 | 1 + (1-1)*99/9 = 1 + 0 = 1 | 1 |
| 4 | 1 + (4-1)*99/9 = 1 + 33 = 34 | 34 |
| 5 | 1 + (5-1)*99/9 = 1 + 44 = 45 | 45 |
| 7 | 1 + (7-1)*99/9 = 1 + 66 = 67 | 67 |
| 10 | 1 + (10-1)*99/9 = 1 + 99 = 100 | 100 |

#### 验证命令

```bash
# 测试单热词转换
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env websocket_cpp

# 测试多热词转换
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4},{"text":"达摩院","weight":7}]' --target_env websocket_cpp

# 测试权重转换功能
python hotwords_adapter.py --test_weights
```

#### 转换日志

```
==================================================
开始热词参数转换
使用指定的目标环境: websocket_cpp
解析热词输入，类型: <class 'list'>
解析完成，共 1 个热词
转换为 WebSocket C++ 服务端格式
权重转换: 4.0 (1-10) -> 34 (1-100)
WebSocket C++ 格式结果: {"阿里云":34}
热词参数转换完成
==================================================

转换结果
==================================================
类型: str
值: {"阿里云":34}
==================================================
```

#### 官方文档示例对比

- **官方示例**: `"{\"阿里巴巴\":20,\"通义实验室\":30}"`
- **转换结果**: `"{\"阿里云\":34}"`

格式完全匹配：
- JSON字符串格式 ✓
- 键为热词文本 ✓
- 值为整数权重 ✓

---

### 2.3 ONNX Runtime 部署

#### 官方文档格式

根据 `runtime/onnxruntime/src/bias-lm.h` 和 `runtime/onnxruntime/src/bias-lm.cpp`:

**C++ 实现分析**（bias-lm.h:42-135）:

```cpp
// 构造函数1：从文件加载热词
BiasLm(const string &hws_file, const string &cfg_file, 
       const PhoneSet& phn_set, const Vocab& vocab) {
    // 热词文件格式：每行一个热词
    // 格式1: 仅热词文本
    // 格式2: 热词\t权重（制表符分隔）
    // 示例: "阿里巴巴\t20" 或 "达摩院"
    
    while (getline(ifs_hws, line)) {
        SplitStringToVector(line, "\t", true, &text);
        if (text.size() > 1) {
            score = std::stof(text[1]);  // 有权重
        }
        // 处理热词文本...
    }
}

// 构造函数2：从map加载热词
BiasLm(unordered_map<string, int> &hws_map, int inc_bias,
       const PhoneSet& phn_set, const Vocab& vocab) {
    // 使用 unordered_map<string, int> 格式
    // 键: 热词文本
    // 值: 权重
    for (const pair<string, int>& kv : hws_map) {
        score = kv.second;
        // 处理热词文本...
    }
}
```

**权重处理**（bias-lm.cpp:31-56）:
```cpp
void BiasLm::BuildGraph(std::vector<std::vector<int>> &split_id_vec,
                         std::vector<float> &custom_weight) {
    // custom_weight 是 float 类型
    // 权重用于构建前缀树的 Final 权重
    for (auto& x : split_id_vec) {
        float w = custom_weight[id++];  // 使用 float 权重
        // ...
        prefix_tree->SetFinal(next_state, w);  // 设置为 Final 权重
    }
}
```

**支持的格式**:
1. **文件格式**: 每行一个热词，格式为 `"热词\t权重"`（制表符分隔）或仅 `"热词"`
2. **内存格式**: `unordered_map<string, int>` 或 `unordered_map<string, float>`

#### 转换结果

| 输入 | 输出 |
|------|------|
| `[{"text":"阿里云","weight":4}]` | `[{"text":"阿里云","weight":4}]` |

**设计说明**: ONNX Runtime部署保持与输入相同的列表格式，因为：
1. ONNX Runtime的C++实现支持灵活的权重类型（int或float）
2. 列表格式便于后续转换为文件格式或map格式
3. 保持原权重值，用户可根据实际需求调整

#### 验证命令

```bash
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env onnx_runtime
```

#### 转换日志

```
==================================================
开始热词参数转换
使用指定的目标环境: onnx_runtime
解析热词输入，类型: <class 'list'>
解析完成，共 1 个热词
转换为 ONNX Runtime 部署格式
ONNX Runtime 格式结果: [{"text":"阿里云","weight":4.0}]
热词参数转换完成
==================================================

转换结果
==================================================
类型: list
值: [
  {
    "text": "阿里云",
    "weight": 4.0
  }
]
==================================================
```

#### 后续使用建议

转换后的列表格式可进一步处理：

1. **转换为文件格式**（用于热词文件）:
```python
def to_onnx_file_format(hotwords_list, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        for hw in hotwords_list:
            # 格式: 热词\t权重
            f.write(f"{hw['text']}\t{hw['weight']}\n")
```

2. **转换为Map格式**（用于C++接口）:
```python
def to_onnx_map_format(hotwords_list):
    return {hw['text']: hw['weight'] for hw in hotwords_list}
```

---

## 3. 权重转换详细说明

### 3.1 转换公式

**线性映射公式**:
```
target_weight = target_min + (weight - source_min) * (target_max - target_min) / (source_max - source_min)
```

**参数定义**:
- `source_min`: 源范围最小值（默认: 1）
- `source_max`: 源范围最大值（默认: 10）
- `target_min`: 目标范围最小值（WebSocket: 1）
- `target_max`: 目标范围最大值（WebSocket: 100）

### 3.2 测试用例验证

#### 测试用例 1: 权重 = 1（最小值）

| 参数 | 值 |
|------|-----|
| 输入权重 | 1 |
| source_min | 1 |
| source_max | 10 |
| target_min | 1 |
| target_max | 100 |

**计算过程**:
```
normalized = (1 - 1) / (10 - 1) = 0 / 9 = 0
target_weight = 1 + 0 * (100 - 1) = 1 + 0 = 1
```

**结果**: 输入 1 → 输出 1 ✓

#### 测试用例 2: 权重 = 4（示例输入）

| 参数 | 值 |
|------|-----|
| 输入权重 | 4 |
| source_min | 1 |
| source_max | 10 |
| target_min | 1 |
| target_max | 100 |

**计算过程**:
```
normalized = (4 - 1) / (10 - 1) = 3 / 9 = 0.333...
target_weight = 1 + 0.333... * (100 - 1) = 1 + 33 = 34
```

**结果**: 输入 4 → 输出 34 ✓

#### 测试用例 3: 权重 = 5（中间值）

| 参数 | 值 |
|------|-----|
| 输入权重 | 5 |
| source_min | 1 |
| source_max | 10 |
| target_min | 1 |
| target_max | 100 |

**计算过程**:
```
normalized = (5 - 1) / 9 = 4 / 9 = 0.444...
target_weight = 1 + 0.444... * 99 = 1 + 44 = 45
```

**结果**: 输入 5 → 输出 45 ✓

#### 测试用例 4: 权重 = 7

| 参数 | 值 |
|------|-----|
| 输入权重 | 7 |
| source_min | 1 |
| source_max | 10 |
| target_min | 1 |
| target_max | 100 |

**计算过程**:
```
normalized = (7 - 1) / 9 = 6 / 9 = 0.666...
target_weight = 1 + 0.666... * 99 = 1 + 66 = 67
```

**结果**: 输入 7 → 输出 67 ✓

#### 测试用例 5: 权重 = 10（最大值）

| 参数 | 值 |
|------|-----|
| 输入权重 | 10 |
| source_min | 1 |
| source_max | 10 |
| target_min | 1 |
| target_max | 100 |

**计算过程**:
```
normalized = (10 - 1) / 9 = 9 / 9 = 1.0
target_weight = 1 + 1.0 * 99 = 1 + 99 = 100
```

**结果**: 输入 10 → 输出 100 ✓

### 3.3 边界情况测试

#### 测试用例 6: 权重 = 0（低于最小值）

| 参数 | 值 |
|------|-----|
| 输入权重 | 0 |
| 处理方式 | 边界限制为 source_min (1) |

**计算过程**:
```
weight = max(1, min(10, 0)) = 1
normalized = (1 - 1) / 9 = 0
target_weight = 1 + 0 = 1
```

**结果**: 输入 0 → 输出 1 ✓

#### 测试用例 7: 权重 = 15（超过最大值）

| 参数 | 值 |
|------|-----|
| 输入权重 | 15 |
| 处理方式 | 边界限制为 source_max (10) |

**计算过程**:
```
weight = max(1, min(10, 15)) = 10
normalized = (10 - 1) / 9 = 1.0
target_weight = 1 + 99 = 100
```

**结果**: 输入 15 → 输出 100 ✓

### 3.4 测试用例汇总表

| 测试用例 | 输入权重 | 预期输出 | 实际输出 | 状态 |
|----------|----------|----------|----------|------|
| 1 | 1 | 1 | 1 | ✓ 通过 |
| 2 | 4 | 34 | 34 | ✓ 通过 |
| 3 | 5 | 45 | 45 | ✓ 通过 |
| 4 | 7 | 67 | 67 | ✓ 通过 |
| 5 | 10 | 100 | 100 | ✓ 通过 |
| 6 | 0（边界） | 1 | 1 | ✓ 通过 |
| 7 | 15（边界） | 100 | 100 | ✓ 通过 |

---

## 4. 运行时环境检测

### 4.1 检测策略

`HotwordsAdapter.detect_environment()` 方法按以下优先级检测环境：

1. **命令行参数**: 检查 `--target_env` 参数
2. **环境变量**: 检查 `FUNASR_TARGET_ENV` 环境变量
3. **模块导入检测**:
   - 尝试导入 `funasr_onnx` → `onnx_runtime`
   - 尝试导入 `_C`（C++扩展）→ `websocket_cpp`
   - 尝试导入 `funasr.AutoModel` → `python_sdk`
4. **默认**: `python_sdk`

### 4.2 验证示例

```python
from hotwords_adapter import HotwordsAdapter

adapter = HotwordsAdapter()
env = adapter.detect_environment()
print(f"检测到的环境: {env}")
```

---

## 5. 多热词转换测试

### 5.1 测试输入

```json
[
    {"text":"阿里云","weight":4},
    {"text":"达摩院","weight":7},
    {"text":"通义实验室","weight":10}
]
```

### 5.2 Python SDK 转换结果

**输出**:
```
"阿里云 达摩院 通义实验室"
```

### 5.3 WebSocket C++ 转换结果

**输出**:
```json
{"阿里云":34,"达摩院":67,"通义实验室":100}
```

**权重转换验证**:
- 阿里云 (4): 1 + (4-1)*99/9 = 34 ✓
- 达摩院 (7): 1 + (7-1)*99/9 = 67 ✓
- 通义实验室 (10): 1 + (10-1)*99/9 = 100 ✓

### 5.4 ONNX Runtime 转换结果

**输出**:
```json
[
    {"text":"阿里云","weight":4.0},
    {"text":"达摩院","weight":7.0},
    {"text":"通义实验室","weight":10.0}
]
```

---

## 6. 代码集成示例

### 6.1 Python SDK 集成

```python
from funasr import AutoModel
from hotwords_adapter import adapt_hotwords

# 原始热词配置
hotwords_config = [{"text":"阿里云","weight":4}]

# 转换为 Python SDK 格式
hotwords_str = adapt_hotwords(hotwords_config, "python_sdk")

# 初始化模型
model = AutoModel(
    model="paraformer-zh",
    hotword=hotwords_str  # 传入转换后的热词
)

# 推理
result = model.generate(input="test.wav")
```

### 6.2 WebSocket 客户端集成

```python
import json
import websockets
from hotwords_adapter import adapt_hotwords

# 原始热词配置
hotwords_config = [
    {"text":"阿里云","weight":4},
    {"text":"达摩院","weight":7}
]

# 转换为 WebSocket 格式
hotwords_json = adapt_hotwords(hotwords_config, "websocket_cpp")

# 构建消息
message = {
    "mode": "offline",
    "wav_name": "test.wav",
    "wav_format": "wav",
    "is_speaking": True,
    "hotwords": hotwords_json,  # 转换后的JSON字符串
    "itn": True
}

# 发送消息
async with websockets.connect("ws://localhost:10095") as ws:
    await ws.send(json.dumps(message))
```

### 6.3 ONNX Runtime 集成

```python
from hotwords_adapter import adapt_hotwords

# 原始热词配置
hotwords_config = [{"text":"阿里云","weight":4}]

# 转换为 ONNX Runtime 格式
hotwords_list = adapt_hotwords(hotwords_config, "onnx_runtime")

# 选项1: 保存为热词文件
with open("hotwords.txt", "w", encoding="utf-8") as f:
    for hw in hotwords_list:
        # ONNX Runtime 文件格式: 热词\t权重
        f.write(f"{hw['text']}\t{hw['weight']}\n")

# 选项2: 转换为字典格式
hotwords_map = {hw['text']: hw['weight'] for hw in hotwords_list}
```

---

## 7. 结论

### 7.1 验收标准达成情况

| 验收标准 | 状态 | 说明 |
|----------|------|------|
| 手动运行脚本输出格式与官方文档一致 | ✓ 通过 | 三种环境格式均验证通过 |
| 转换公式可复现 | ✓ 通过 | 提供完整公式推导和7个测试用例 |
| 至少3个权重测试用例 | ✓ 通过 | 测试用例1-5，共5个基础用例+2个边界用例 |
| 运行时环境检测 | ✓ 通过 | 支持命令行参数、环境变量、模块导入检测 |
| 转换日志输出 | ✓ 通过 | 每次转换输出详细日志 |

### 7.2 文件清单

- **`hotwords_adapter.py`**: 热词参数兼容性中间件主脚本
  - `HotwordsAdapter` 类：提供完整的转换功能
  - `adapt_hotwords()` 函数：便捷调用接口
  - 命令行入口：支持 `--hotwords`、`--target_env`、`--show_logs`、`--test_weights` 参数

- **`test_report.md`**: 本测试报告
  - 三种环境的转换结果
  - 权重转换公式推导
  - 7个测试用例验证
  - 代码集成示例

### 7.3 使用方法

```bash
# 帮助信息
python hotwords_adapter.py --help

# 转换为 Python SDK 格式
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env python_sdk

# 转换为 WebSocket C++ 格式
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env websocket_cpp

# 转换为 ONNX Runtime 格式
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env onnx_runtime

# 测试权重转换（显示详细转换过程）
python hotwords_adapter.py --test_weights

# 显示转换日志
python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env websocket_cpp --show_logs
```

---

## 附录

### A. 参考文档

1. `FunASR6/runtime/docs/websocket_protocol_zh.md` - WebSocket通信协议
2. `FunASR6/funasr/models/seaco_paraformer/model.py` - Python SDK热词处理
3. `FunASR6/runtime/onnxruntime/src/bias-lm.h` - ONNX Runtime热词实现
4. `FunASR6/runtime/onnxruntime/src/bias-lm.cpp` - ONNX Runtime热词处理逻辑

### B. 官方文档中的热词示例

**WebSocket C++ 服务端示例**（来自 websocket_protocol_zh.md）:
```json
{"mode": "offline", "wav_name": "wav_name", "hotwords":"{\"阿里巴巴\":20,\"通义实验室\":30}"}
```

**热词文件格式**（来自 runtime/websocket/hotwords.txt）:
```
1→阿里巴巴 20
2→通义实验室 30
```

### C. 权重转换可视化

```
输入权重范围: 1 ───────────────────── 10
              │                         │
              │    线性映射 (×11 + 1)   │
              ▼                         ▼
输出权重范围: 1 ───────────────────── 100

映射关系:
  1  →  1     (1 + 0×11)
  4  →  34    (1 + 3×11)
  5  →  45    (1 + 4×11)
  7  →  67    (1 + 6×11)
  10 →  100   (1 + 9×11)
```
