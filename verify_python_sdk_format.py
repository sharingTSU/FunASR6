#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""验证 Python SDK 格式输出"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hotwords_adapter import HotwordsAdapter, adapt_hotwords


def main():
    adapter = HotwordsAdapter()
    
    print("=" * 60)
    print("验证 Python SDK 格式输出")
    print("=" * 60)
    
    hotwords_input = [
        {"text": "阿里云", "weight": 4},
        {"text": "达摩院", "weight": 7},
    ]
    
    print(f"\n输入: {json.dumps(hotwords_input, ensure_ascii=False)}")
    
    print("\n" + "-" * 60)
    print("测试1: Python SDK 格式")
    print("-" * 60)
    
    result = adapter.adapt_hotwords(hotwords_input, "python_sdk")
    
    print(f"\n输出类型: {type(result).__name__}")
    print(f"输出值:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    print("\n" + "-" * 60)
    print("测试2: WebSocket C++ 格式 (权重 ×5)")
    print("-" * 60)
    
    result2 = adapter.adapt_hotwords(hotwords_input, "websocket_cpp")
    
    print(f"\n输出类型: {type(result2).__name__}")
    print(f"输出值: {result2}")
    
    print("\n" + "-" * 60)
    print("测试3: ONNX Runtime 格式")
    print("-" * 60)
    
    result3 = adapter.adapt_hotwords(hotwords_input, "onnx_runtime")
    
    print(f"\n输出类型: {type(result3).__name__}")
    print(f"输出值:")
    print(json.dumps(result3, ensure_ascii=False, indent=2))
    
    print("\n" + "-" * 60)
    print("测试4: 自动检测环境（不指定 target_env）")
    print("-" * 60)
    
    result4 = adapter.adapt_hotwords(hotwords_input, target_env=None)
    
    print(f"\n输出类型: {type(result4).__name__}")
    print(f"输出值:")
    print(json.dumps(result4, ensure_ascii=False, indent=2))
    
    print("\n" + "=" * 60)
    print("验证结果汇总")
    print("=" * 60)
    
    print(f"""
输入: [{{"text":"阿里云","weight":4}}, {{"text":"达摩院","weight":7}}]

三种环境输出格式:

1. Python SDK (返回 list, 保留权重):
   类型: {type(result).__name__}
   值: {json.dumps(result, ensure_ascii=False)}

2. WebSocket C++ (返回 str, 权重×5):
   类型: {type(result2).__name__}
   值: {result2}
   (验证: 4×5=20, 7×5=35 ✓)

3. ONNX Runtime (返回 list, 保留权重):
   类型: {type(result3).__name__}
   值: {json.dumps(result3, ensure_ascii=False)}

4. 自动检测 (默认 python_sdk):
   类型: {type(result4).__name__}
   值: {json.dumps(result4, ensure_ascii=False)}
""")
    
    if isinstance(result, list) and len(result) == 2:
        if result[0] == {"text": "阿里云", "weight": 4.0}:
            print("✓ Python SDK 格式正确：返回列表，权重已保留")
        else:
            print(f"✗ Python SDK 格式错误：预期 {{{{'text': '阿里云', 'weight': 4.0}}}}，实际 {result[0]}")
    else:
        print("✗ Python SDK 格式错误：应返回 list 类型")
    
    if isinstance(result2, str):
        try:
            result2_dict = json.loads(result2)
            if result2_dict == {"阿里云": 20, "达摩院": 35}:
                print("✓ WebSocket C++ 格式正确：返回JSON字符串，权重×5 (4→20, 7→35)")
            else:
                print(f"✗ WebSocket C++ 格式错误：预期 {{{{'阿里云': 20, '达摩院': 35}}}}，实际 {result2_dict}")
        except json.JSONDecodeError:
            print("✗ WebSocket C++ 格式错误：不是有效的JSON字符串")
    else:
        print("✗ WebSocket C++ 格式错误：应返回 str 类型")


if __name__ == "__main__":
    main()
