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
    WEBSOCKET_MAX_WEIGHT = 100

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
        1. 检查命令行参数
        2. 检查环境变量
        3. 尝试导入特定模块（如 _C 扩展）
        4. 默认返回 python_sdk
        """
        self._log("开始运行时环境检测...")

        if "--target_env" in sys.argv:
            idx = sys.argv.index("--target_env")
            if idx + 1 < len(sys.argv):
                env = sys.argv[idx + 1]
                self._log(f"从命令行参数检测到环境: {env}")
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
            pass

        try:
            import _C
            self._log("检测到 _C 扩展模块，环境为: websocket_cpp")
            return self.ENV_WEBSOCKET_CPP
        except ImportError:
            pass

        try:
            from funasr import AutoModel
            self._log("检测到 AutoModel，环境为: python_sdk")
            return self.ENV_PYTHON_SDK
        except ImportError:
            pass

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
        
        Args:
            weight: 原始权重值
            source_min: 源范围最小值
            source_max: 源范围最大值
            target_min: 目标范围最小值
            target_max: 目标范围最大值
        
        Returns:
            转换后的权重值（整数）
        """
        if source_min == source_max:
            self._log(f"源范围无效，使用默认权重: {target_min}", "WARNING")
            return int(target_min)

        weight = float(weight)
        weight = max(source_min, min(source_max, weight))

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
                self._log("将字符串解析为空格分隔的热词列表")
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

    def adapt_for_python_sdk(self, hotwords_list: List[Dict]) -> str:
        """
        转换为 Python SDK 格式
        
        Python SDK 支持的格式：
        - 空格分隔的字符串: "阿里云 达摩院"
        - 或文件路径（此处返回字符串格式）
        
        注意：Python SDK 的 generate_hotwords_list 方法不使用权重参数，
        仅使用热词文本进行分词和ID转换
        """
        self._log("转换为 Python SDK 格式")

        if not hotwords_list:
            self._log("热词列表为空，返回空字符串")
            return ""

        texts = [hw["text"] for hw in hotwords_list if hw.get("text")]
        result = " ".join(texts)

        self._log(f"Python SDK 格式结果: {result}")
        return result

    def adapt_for_websocket_cpp(self, hotwords_list: List[Dict]) -> str:
        """
        转换为 WebSocket C++ 服务端格式
        
        WebSocket C++ 格式：
        - JSON字符串: '{"阿里云":20,"通义实验室":30}'
        - 权重范围: 1-100（根据文档示例推断）
        
        输入权重范围: 1-10（示例输入 weight=4）
        输出权重范围: 1-100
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
            - python_sdk: 空格分隔的字符串
            - websocket_cpp: JSON字符串格式的字典
            - onnx_runtime: 列表格式或空列表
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


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(
        description="热词参数多场景兼容性中间件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env python_sdk
  python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env websocket_cpp
  python hotwords_adapter.py --hotwords '[{"text":"阿里云","weight":4}]' --target_env onnx_runtime

支持的目标环境:
  - python_sdk: Python SDK（AutoModel 直接调用）
  - websocket_cpp: WebSocket C++ 服务端
  - onnx_runtime: ONNX Runtime 部署

权重转换公式 (线性映射):
  target_weight = target_min + (weight - source_min) * (target_max - target_min) / (source_max - source_min)
        """
    )

    parser.add_argument(
        "--hotwords", 
        type=str, 
        required=False,
        help='热词JSON字符串，例如: [{"text":"阿里云","weight":4}]'
    )
    parser.add_argument(
        "--target_env", 
        type=str, 
        default=None,
        choices=["python_sdk", "websocket_cpp", "onnx_runtime"],
        help="目标环境，不指定则自动检测"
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

    args = parser.parse_args()

    adapter = HotwordsAdapter()

    if args.test_weights:
        print("\n" + "=" * 60)
        print("权重转换测试")
        print("=" * 60)
        print(f"输入权重范围: {adapter.INPUT_MIN_WEIGHT} - {adapter.INPUT_MAX_WEIGHT}")
        print(f"输出权重范围: {adapter.WEBSOCKET_MIN_WEIGHT} - {adapter.WEBSOCKET_MAX_WEIGHT}")
        print("-" * 60)

        test_cases = [1, 4, 5, 7, 10]
        print(f"\n测试用例权重: {test_cases}")
        print("\n转换公式:")
        print("  target_weight = target_min + (weight - source_min) * (target_max - target_min) / (source_max - source_min)")
        print("\n转换结果:")

        for w in test_cases:
            result = adapter.convert_weight(
                weight=w,
                source_min=adapter.INPUT_MIN_WEIGHT,
                source_max=adapter.INPUT_MAX_WEIGHT,
                target_min=adapter.WEBSOCKET_MIN_WEIGHT,
                target_max=adapter.WEBSOCKET_MAX_WEIGHT
            )
            print(f"  输入权重 {w:2d} -> 输出权重 {result:3d}")

        print("=" * 60)
        return

    if args.hotwords is None:
        parser.error("the following arguments are required: --hotwords")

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
