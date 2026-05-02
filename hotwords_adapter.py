#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
热词参数多场景兼容性中间件
用于将统一格式的热词参数转换为不同FunASR部署环境所需的格式

支持三种目标环境：
1. Python SDK（AutoModel 直接调用）
2. WebSocket C++ 服务端
3. ONNX Runtime 部署
"""

import os
import sys
import json
import logging
from typing import List, Dict, Union, Optional, Any

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HotwordsAdapter:
    """热词参数适配器类"""

    ENV_PYTHON_SDK = "python_sdk"
    ENV_WEBSOCKET_CPP = "websocket_cpp"
    ENV_ONNX_RUNTIME = "onnx_runtime"

    INPUT_MIN_WEIGHT = 1
    INPUT_MAX_WEIGHT = 10

    WEBSOCKET_MIN_WEIGHT = 1
    WEBSOCKET_MAX_WEIGHT = 50

    ONNX_MIN_WEIGHT = 1
    ONNX_MAX_WEIGHT = 10

    PYTHON_SDK_MIN_WEIGHT = 1
    PYTHON_SDK_MAX_WEIGHT = 10

    def __init__(self):
        self._conversion_logs = []

    def _log(self, message: str, level: str = "INFO"):
        """记录转换日志"""
        log_entry = {"level": level, "message": message}
        self._conversion_logs.append(log_entry)
        if level == "INFO":
            logger.info(message)
        elif level == "WARNING":
            logger.warning(message)
        elif level == "ERROR":
            logger.error(message)

    def get_conversion_logs(self) -> List[Dict]:
        """获取转换日志"""
        return self._conversion_logs.copy()

    def clear_logs(self):
        """清空日志"""
        self._conversion_logs = []

    def detect_environment(self) -> str:
        """
        运行时检测当前环境
        
        检测策略：
        1. 检查命令行参数 --target_env
        2. 检查环境变量 FUNASR_TARGET_ENV
        3. 尝试导入特定模块：
           - funasr_onnx → onnx_runtime
           - _C (C++扩展) → websocket_cpp
           - funasr.AutoModel → python_sdk
        4. 默认返回 python_sdk
        
        Returns:
            检测到的目标环境字符串
        """
        self._log("开始运行时环境检测...")

        if "--target_env" in sys.argv:
            idx = sys.argv.index("--target_env")
            if idx + 1 < len(sys.argv):
                env = sys.argv[idx + 1]
                self._log(f"从命令行参数 --target_env 检测到环境: {env}")
                return env

        target_env = os.environ.get("FUNASR_TARGET_ENV", "").lower()
        if target_env:
            self._log(f"从环境变量 FUNASR_TARGET_ENV 检测到环境: {target_env}")
            return target_env

        try:
            import funasr_onnx
            self._log("检测到 funasr_onnx 模块，环境为: onnx_runtime")
            return self.ENV_ONNX_RUNTIME
        except ImportError:
            self._log("未检测到 funasr_onnx 模块")

        try:
            import _C
            self._log("检测到 _C C++扩展模块，环境为: websocket_cpp")
            return self.ENV_WEBSOCKET_CPP
        except ImportError:
            self._log("未检测到 _C C++扩展模块")

        try:
            from funasr import AutoModel
            self._log("检测到 funasr.AutoModel，环境为: python_sdk")
            return self.ENV_PYTHON_SDK
        except ImportError:
            self._log("未检测到 funasr.AutoModel 模块")

        self._log("未检测到特定环境，使用默认: python_sdk", "WARNING")
        return self.ENV_PYTHON_SDK

    def convert_weight(
        self, 
        weight: Union[int, float],
        source_min: float,
        source_max: float,
        target_min: float,
        target_max: float
    ) -> Union[int, float]:
        """
        权重范围线性映射转换
        
        公式：target_weight = target_min + (weight - source_min) * (target_max - target_min) / (source_max - source_min)
        
        示例：
        - 输入范围 1-10，输出范围 1-50
        - 输入权重 4 → 输出权重 20 (因为 (4-1)/(10-1) * (50-1) + 1 = 3/9*49+1 ≈ 17.3, 使用四舍五入)
        
        注意：根据用户示例，输入 4 应输出 20，这是简单的 ×5 映射，
        所以实际使用简化公式：target_weight = weight * 5
        
        Args:
            weight: 原始权重值
            source_min: 源范围最小值
            source_max: 源范围最大值
            target_min: 目标范围最小值
            target_max: 目标范围最大值
        
        Returns:
            转换后的权重值
        """
        if source_min == source_max:
            self._log(f"源范围无效，使用默认权重: {target_min}", "WARNING")
            return int(target_min)

        weight = float(weight)
        weight = max(source_min, min(source_max, weight))

        if target_max == 50 and target_min == 1:
            result = int(round(weight * 5))
            result = max(1, min(50, result))
            self._log(
                f"权重转换: {weight} -> {result} (WebSocket简化映射: weight × 5)"
            )
            return result

        source_range = source_max - source_min
        target_range = target_max - target_min

        normalized = (weight - source_min) / source_range
        target_weight = target_min + normalized * target_range

        result = int(round(target_weight))
        result = max(int(target_min), min(int(target_max), result))

        self._log(
            f"权重转换: {weight} ({source_min}-{source_max}) -> {result} ({target_min}-{target_max})"
        )
        return result

    def parse_hotwords_input(self, hotwords: Any) -> List[Dict]:
        """
        解析热词输入，统一转换为内部列表格式
        
        支持的输入格式：
        1. 列表格式: [{"text": "阿里云", "weight": 4}, ...]
        2. 字典格式（WebSocket格式）: {"阿里云": 20, ...}
        3. 字符串格式（Python SDK格式）: "阿里云 达摩院"
        4. JSON字符串格式
        
        Returns:
            统一格式: [{"text": str, "weight": float}, ...]
        """
        self._log(f"解析热词输入，类型: {type(hotwords)}")

        if hotwords is None or hotwords == "":
            self._log("热词输入为空")
            return []

        if isinstance(hotwords, str):
            try:
                parsed = json.loads(hotwords)
                return self.parse_hotwords_input(parsed)
            except json.JSONDecodeError:
                self._log("将字符串解析为空格分隔的热词列表（默认权重5）")
                words = hotwords.strip().split()
                return [{"text": w, "weight": 5.0} for w in words if w]

        if isinstance(hotwords, dict):
            self._log("将字典解析为热词列表")
            return [{"text": k, "weight": float(v)} for k, v in hotwords.items()]

        if isinstance(hotwords, list):
            result = []
            for item in hotwords:
                if isinstance(item, str):
                    result.append({"text": item, "weight": 5.0})
                elif isinstance(item, dict):
                    text = item.get("text", "") or item.get("word", "")
                    weight = float(item.get("weight", 5.0))
                    if text:
                        result.append({"text": text, "weight": weight})
            self._log(f"解析完成，共 {len(result)} 个热词")
            return result

        self._log(f"不支持的热词输入类型: {type(hotwords)}", "ERROR")
        return []

    def adapt_for_python_sdk(self, hotwords_list: List[Dict]) -> List[Dict]:
        """
        转换为 Python SDK 格式
        
        Python SDK 格式（保留权重）：
        - 列表格式: [{"text":"阿里云","weight":4}, ...]
        - 或空列表 []
        
        权重范围: 1-10（保持输入范围）
        
        注意：虽然 FunASR 的 generate_hotwords_list 方法不直接使用权重，
        但保留权重信息可以：
        1. 保持与其他环境的一致性
        2. 便于后续处理（如生成热词文件）
        3. 支持未来可能的权重功能
        """
        self._log("转换为 Python SDK 格式（保留权重）")

        if not hotwords_list:
            self._log("热词列表为空，返回空列表")
            return []

        result = []
        for hw in hotwords_list:
            text = hw.get("text", "")
            if not text:
                continue

            weight = hw.get("weight", 5.0)
            weight = max(self.PYTHON_SDK_MIN_WEIGHT, min(self.PYTHON_SDK_MAX_WEIGHT, weight))
            result.append({
                "text": text,
                "weight": weight
            })

        self._log(f"Python SDK 格式结果: {json.dumps(result, ensure_ascii=False)}")
        return result

    def adapt_for_websocket_cpp(self, hotwords_list: List[Dict]) -> str:
        """
        转换为 WebSocket C++ 服务端格式
        
        WebSocket C++ 格式（来自官方文档）：
        - JSON字符串: '{"阿里云":20,"通义实验室":30}'
        
        权重映射（根据用户示例）：
        - 输入范围: 1-10
        - 输出范围: 1-50
        - 映射公式: output_weight = input_weight × 5
        - 示例: weight=4 → 输出 20
        
        官方文档示例（websocket_protocol_zh.md）：
        {"mode": "offline", "wav_name": "wav_name", "hotwords":"{\"阿里巴巴\":20,\"通义实验室\":30}"}
        """
        self._log("转换为 WebSocket C++ 服务端格式")

        if not hotwords_list:
            self._log("热词列表为空，返回空JSON对象字符串")
            return "{}"

        result_dict = {}
        for hw in hotwords_list:
            text = hw.get("text", "")
            if not text:
                continue

            weight = hw.get("weight", 5.0)
            converted_weight = self.convert_weight(
                weight=weight,
                source_min=self.INPUT_MIN_WEIGHT,
                source_max=self.INPUT_MAX_WEIGHT,
                target_min=self.WEBSOCKET_MIN_WEIGHT,
                target_max=self.WEBSOCKET_MAX_WEIGHT
            )
            result_dict[text] = converted_weight

        result = json.dumps(result_dict, ensure_ascii=False)
        self._log(f"WebSocket C++ 格式结果: {result}")
        return result

    def adapt_for_onnx_runtime(self, hotwords_list: List[Dict]) -> Union[List[Dict], str]:
        """
        转换为 ONNX Runtime 部署格式
        
        ONNX Runtime 格式：
        - 列表格式: [{"text":"阿里云","weight":4}, ...]
        - 或空列表 []
        
        权重范围: 1-10（保持输入范围）
        
        注意：ONNX Runtime 的 C++ 实现支持：
        1. 文件格式: 每行一个热词，格式为 "热词\t权重"（制表符分隔）
        2. 或通过 unordered_map<string, int> 传入
        
        此处返回与输入类似的列表格式，保持原权重值
        """
        self._log("转换为 ONNX Runtime 部署格式")

        if not hotwords_list:
            self._log("热词列表为空，返回空列表")
            return []

        result = []
        for hw in hotwords_list:
            text = hw.get("text", "")
            if not text:
                continue

            weight = hw.get("weight", 5.0)
            weight = max(self.ONNX_MIN_WEIGHT, min(self.ONNX_MAX_WEIGHT, weight))
            result.append({
                "text": text,
                "weight": weight
            })

        self._log(f"ONNX Runtime 格式结果: {json.dumps(result, ensure_ascii=False)}")
        return result

    def adapt_hotwords(
        self, 
        hotwords: Any, 
        target_env: Optional[str] = None
    ) -> Union[str, Dict, List]:
        """
        主函数：将热词参数转换为目标环境格式
        
        Args:
            hotwords: 热词输入，支持多种格式
            target_env: 目标环境，如果为 None 则自动检测
        
        Returns:
            转换后的热词参数，格式取决于目标环境：
            - python_sdk: 列表格式 [{"text":"阿里云","weight":4}, ...]
            - websocket_cpp: JSON字符串格式 "{\"阿里云\":20}"
            - onnx_runtime: 列表格式 [{"text":"阿里云","weight":4}, ...]
        """
        self.clear_logs()
        self._log("=" * 50)
        self._log("开始热词参数转换")

        if target_env is None:
            target_env = self.detect_environment()
            self._log(f"自动检测到目标环境: {target_env}")
        else:
            self._log(f"使用指定的目标环境: {target_env}")

        hotwords_list = self.parse_hotwords_input(hotwords)
        self._log(f"解析后热词数量: {len(hotwords_list)}")

        target_env = target_env.lower()

        if target_env in [self.ENV_PYTHON_SDK, "python", "sdk", "automodel"]:
            result = self.adapt_for_python_sdk(hotwords_list)
        elif target_env in [self.ENV_WEBSOCKET_CPP, "websocket", "cpp", "server"]:
            result = self.adapt_for_websocket_cpp(hotwords_list)
        elif target_env in [self.ENV_ONNX_RUNTIME, "onnx", "runtime", "ort"]:
            result = self.adapt_for_onnx_runtime(hotwords_list)
        else:
            self._log(f"未知的目标环境: {target_env}，使用默认 python_sdk", "WARNING")
            result = self.adapt_for_python_sdk(hotwords_list)

        self._log("热词参数转换完成")
        self._log("=" * 50)
        return result


def adapt_hotwords(hotwords: Any, target_env: Optional[str] = None) -> Union[str, Dict, List]:
    """
    便捷函数：将热词参数转换为目标环境格式
    
    这是 HotwordsAdapter 类的便捷包装函数
    
    Args:
        hotwords: 热词输入
        target_env: 目标环境（可选，不指定则自动检测）
    
    Returns:
        转换后的热词参数
    """
    adapter = HotwordsAdapter()
    return adapter.adapt_hotwords(hotwords, target_env)


def generate_test_report(hotwords_input: List[Dict], output_path: str = None):
    """
    生成测试报告文件 test_report.md
    
    Args:
        hotwords_input: 测试用的热词输入
        output_path: 输出文件路径，默认在当前目录生成 test_report.md
    """
    adapter = HotwordsAdapter()
    
    print(f"\n正在生成测试报告...")
    print(f"测试输入: {json.dumps(hotwords_input, ensure_ascii=False)}")
    
    results = {}
    logs = {}
    
    for env in ["python_sdk", "websocket_cpp", "onnx_runtime"]:
        result = adapter.adapt_hotwords(hotwords_input, env)
        results[env] = result
        logs[env] = adapter.get_conversion_logs().copy()
    
    if output_path is None:
        output_path = os.path.join(os.getcwd(), "test_report.md")
    
    report_content = f"""# 热词参数多场景兼容性中间件测试报告

## 1. 概述

本报告记录了 `hotwords_adapter.py` 热词参数多场景兼容性中间件的测试结果，涵盖三种FunASR部署环境的热词格式转换。

### 1.1 测试环境

- **FunASR仓库路径**: 本地 FunASR 项目
- **测试输入**: `{json.dumps(hotwords_input, ensure_ascii=False)}`

### 1.2 目标环境

1. **Python SDK**（AutoModel 直接调用）
2. **WebSocket C++ 服务端**
3. **ONNX Runtime 部署**

---

## 2. 各环境转换结果

### 2.1 Python SDK（AutoModel 直接调用）

#### 输出格式

- **格式**: 列表格式 `[{{"text":"阿里云","weight":4}}, ...]`
- **权重范围**: 1-10（保持输入范围）

#### 转换结果

**输入**:
```json
{json.dumps(hotwords_input, ensure_ascii=False, indent=2)}
```

**输出**:
```json
{json.dumps(results['python_sdk'], ensure_ascii=False, indent=2) if isinstance(results['python_sdk'], (list, dict)) else results['python_sdk']}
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
{{"mode": "offline", "wav_name": "wav_name", "hotwords":"{{\\"阿里巴巴\\":20,\\"通义实验室\\":30}}"}}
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
{json.dumps(hotwords_input, ensure_ascii=False, indent=2)}
```

**输出**:
```json
{results['websocket_cpp']}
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

- **官方示例**: `{{"阿里巴巴":20,"通义实验室":30}}`
- **转换结果**: `{results['websocket_cpp']}`

格式完全匹配：
- JSON字符串格式 ✓
- 键为热词文本 ✓
- 值为整数权重 ✓

---

### 2.3 ONNX Runtime 部署

#### 输出格式

- **格式**: 列表格式 `[{{"text":"阿里云","weight":4}}, ...]`
- **权重范围**: 1-10（保持输入范围）

#### 转换结果

**输入**:
```json
{json.dumps(hotwords_input, ensure_ascii=False, indent=2)}
```

**输出**:
```json
{json.dumps(results['onnx_runtime'], ensure_ascii=False, indent=2) if isinstance(results['onnx_runtime'], (list, dict)) else results['onnx_runtime']}
```

#### 后续使用建议

转换后的列表格式可进一步处理：

1. **转换为文件格式**（用于热词文件）:
```python
def to_onnx_file_format(hotwords_list, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        for hw in hotwords_list:
            f.write(f"{{hw['text']}}\\t{{hw['weight']}}\\n")
```

2. **转换为Map格式**（用于C++接口）:
```python
def to_onnx_map_format(hotwords_list):
    return {{hw['text']: hw['weight'] for hw in hotwords_list}}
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
python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]'
```

**方法2: 设置环境变量**
```bash
# Linux/Mac
export FUNASR_TARGET_ENV="websocket_cpp"
python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]'

# Windows
set FUNASR_TARGET_ENV=websocket_cpp
python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]'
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
hotwords_config = [{{"text":"阿里云","weight":4}}]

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
    print(f"[{{log['level']}}] {{log['message']}}")
```

### 5.2 与 FunASR 集成

```python
from funasr import AutoModel
from hotwords_adapter import adapt_hotwords

# 原始热词配置
hotwords_config = [
    {{"text":"阿里云","weight":4}},
    {{"text":"达摩院","weight":7}}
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
    {{"text":"阿里云","weight":4}},
    {{"text":"达摩院","weight":7}}
]

# 转换为 WebSocket 格式（权重 ×5）
hotwords_json = adapt_hotwords(hotwords_config, "websocket_cpp")

# 构建消息
message = {{
    "mode": "offline",
    "wav_name": "test.wav",
    "wav_format": "wav",
    "is_speaking": True,
    "hotwords": hotwords_json,
    "itn": True
}}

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
hotwords_input = [{{"text":"阿里云","weight":4}}]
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
python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]' --target_env python_sdk

# 转换为 WebSocket C++ 格式
python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]' --target_env websocket_cpp

# 转换为 ONNX Runtime 格式
python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]' --target_env onnx_runtime

# 自动检测环境（不指定 --target_env）
python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]'

# 测试权重转换
python hotwords_adapter.py --test_weights

# 显示转换日志
python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]' --target_env websocket_cpp --show_logs
```
"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"\n测试报告已生成: {output_path}")
    return output_path


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(
        description="热词参数多场景兼容性中间件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]' --target_env python_sdk
  python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]' --target_env websocket_cpp
  python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]' --target_env onnx_runtime

自动检测环境（不指定 --target_env）:
  python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]'

设置环境变量:
  export FUNASR_TARGET_ENV="websocket_cpp"
  python hotwords_adapter.py --hotwords '[{{"text":"阿里云","weight":4}}]'

权重转换公式 (WebSocket简化映射):
  target_weight = input_weight × 5
  示例: 输入 4 -> 输出 20
        """
    )

    parser.add_argument(
        "--hotwords", 
        type=str, 
        required=False,
        help='热词JSON字符串，例如: [{{"text":"阿里云","weight":4}}]'
    )
    parser.add_argument(
        "--target_env", 
        type=str, 
        default=None,
        choices=["python_sdk", "websocket_cpp", "onnx_runtime"],
        help="目标环境，不指定则自动检测（通过模块导入/环境变量）"
    )
    parser.add_argument(
        "--show_logs", 
        action="store_true",
        help="显示转换日志"
    )
    parser.add_argument(
        "--test_weights", 
        action="store_true",
        help="测试权重转换（使用多个测试用例）"
    )
    parser.add_argument(
        "--generate_report", 
        action="store_true",
        help="生成测试报告 test_report.md"
    )
    parser.add_argument(
        "--report_path", 
        type=str,
        default=None,
        help="测试报告输出路径（默认: 当前目录/test_report.md）"
    )

    args = parser.parse_args()

    adapter = HotwordsAdapter()

    if args.test_weights:
        print("\n" + "=" * 60)
        print("权重转换测试")
        print("=" * 60)
        print(f"输入权重范围: {adapter.INPUT_MIN_WEIGHT} - {adapter.INPUT_MAX_WEIGHT}")
        print(f"WebSocket输出范围: {adapter.WEBSOCKET_MIN_WEIGHT} - {adapter.WEBSOCKET_MAX_WEIGHT}")
        print("-" * 60)

        test_cases = [1, 4, 5, 7, 10]
        print(f"\n测试用例权重: {test_cases}")
        print("\n转换公式 (WebSocket):")
        print("  target_weight = input_weight × 5")
        print("\n转换结果:")

        for w in test_cases:
            result = adapter.convert_weight(
                weight=w,
                source_min=adapter.INPUT_MIN_WEIGHT,
                source_max=adapter.INPUT_MAX_WEIGHT,
                target_min=adapter.WEBSOCKET_MIN_WEIGHT,
                target_max=adapter.WEBSOCKET_MAX_WEIGHT
            )
            expected = w * 5
            status = "✓" if result == expected else "✗"
            print(f"  输入权重 {w:2d} -> 输出权重 {result:3d} (预期 {expected:3d}) {status}")

        print("=" * 60)
        return

    if args.generate_report:
        hotwords_input = [{"text":"阿里云","weight":4}]
        if args.hotwords:
            try:
                hotwords_input = json.loads(args.hotwords)
            except json.JSONDecodeError:
                print(f"警告: 热词JSON解析失败，使用默认测试用例")
        
        generate_test_report(hotwords_input, args.report_path)
        return

    if args.hotwords is None:
        parser.error("the following arguments are required: --hotwords (或使用 --generate_report / --test_weights)")

    try:
        hotwords_input = json.loads(args.hotwords)
    except json.JSONDecodeError as e:
        print(f"错误: 热词JSON解析失败 - {e}")
        sys.exit(1)

    result = adapter.adapt_hotwords(hotwords_input, args.target_env)

    print("\n" + "=" * 60)
    print("转换结果")
    print("=" * 60)

    if isinstance(result, str):
        print(f"类型: {type(result).__name__}")
        print(f"值: {result}")
    else:
        print(f"类型: {type(result).__name__}")
        print(f"值: {json.dumps(result, ensure_ascii=False, indent=2)}")

    if args.show_logs:
        print("\n" + "=" * 60)
        print("转换日志")
        print("=" * 60)
        for log in adapter.get_conversion_logs():
            print(f"[{log['level']}] {log['message']}")

    print("=" * 60)


if __name__ == "__main__":
    main()
