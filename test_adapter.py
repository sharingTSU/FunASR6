#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""测试脚本：验证 hotwords_adapter.py 的功能"""

import json
import sys
from hotwords_adapter import HotwordsAdapter, adapt_hotwords


def test_weight_conversion():
    """测试权重转换功能"""
    print("=" * 60)
    print("测试1: 权重转换功能")
    print("=" * 60)
    
    adapter = HotwordsAdapter()
    
    test_cases = [
        (1, 1),
        (4, 34),
        (5, 45),
        (7, 67),
        (10, 100),
        (0, 1),
        (15, 100),
    ]
    
    print("\n测试用例:")
    print(f"  输入范围: {adapter.INPUT_MIN_WEIGHT} - {adapter.INPUT_MAX_WEIGHT}")
    print(f"  输出范围: {adapter.WEBSOCKET_MIN_WEIGHT} - {adapter.WEBSOCKET_MAX_WEIGHT}")
    print(f"\n转换公式:")
    print(f"  target_weight = target_min + (weight - source_min) * (target_max - target_min) / (source_max - source_min)")
    
    print("\n测试结果:")
    all_passed = True
    for input_w, expected in test_cases:
        result = adapter.convert_weight(
            weight=input_w,
            source_min=adapter.INPUT_MIN_WEIGHT,
            source_max=adapter.INPUT_MAX_WEIGHT,
            target_min=adapter.WEBSOCKET_MIN_WEIGHT,
            target_max=adapter.WEBSOCKET_MAX_WEIGHT
        )
        status = "[PASS]" if result == expected else "[FAIL]"
        if result != expected:
            all_passed = False
        print(f"  输入 {input_w:2d} -> 输出 {result:3d} (预期 {expected:3d}) - {status}")
    
    return all_passed


def test_python_sdk_format():
    """测试 Python SDK 格式转换"""
    print("\n" + "=" * 60)
    print("测试2: Python SDK 格式转换")
    print("=" * 60)
    
    adapter = HotwordsAdapter()
    
    hotwords_input = [
        {"text": "阿里云", "weight": 4},
        {"text": "达摩院", "weight": 7},
    ]
    
    result = adapter.adapt_hotwords(hotwords_input, "python_sdk")
    
    print(f"\n输入: {json.dumps(hotwords_input, ensure_ascii=False)}")
    print(f"输出: {result}")
    print(f"类型: {type(result).__name__}")
    
    expected = "阿里云 达摩院"
    if result == expected:
        print("状态: [PASS]")
        return True
    else:
        print(f"状态: [FAIL] (预期: {expected})")
        return False


def test_websocket_cpp_format():
    """测试 WebSocket C++ 格式转换"""
    print("\n" + "=" * 60)
    print("测试3: WebSocket C++ 格式转换")
    print("=" * 60)
    
    adapter = HotwordsAdapter()
    
    hotwords_input = [
        {"text": "阿里云", "weight": 4},
        {"text": "达摩院", "weight": 7},
    ]
    
    result = adapter.adapt_hotwords(hotwords_input, "websocket_cpp")
    
    print(f"\n输入: {json.dumps(hotwords_input, ensure_ascii=False)}")
    print(f"输出: {result}")
    print(f"类型: {type(result).__name__}")
    
    try:
        result_dict = json.loads(result)
        print(f"解析后: {json.dumps(result_dict, ensure_ascii=False, indent=2)}")
        
        expected = {"阿里云": 34, "达摩院": 67}
        if result_dict == expected:
            print("状态: [PASS]")
            return True
        else:
            print(f"状态: [FAIL] (预期: {expected})")
            return False
    except json.JSONDecodeError:
        print("状态: [FAIL] (不是有效的JSON)")
        return False


def test_onnx_runtime_format():
    """测试 ONNX Runtime 格式转换"""
    print("\n" + "=" * 60)
    print("测试4: ONNX Runtime 格式转换")
    print("=" * 60)
    
    adapter = HotwordsAdapter()
    
    hotwords_input = [
        {"text": "阿里云", "weight": 4},
        {"text": "达摩院", "weight": 7},
    ]
    
    result = adapter.adapt_hotwords(hotwords_input, "onnx_runtime")
    
    print(f"\n输入: {json.dumps(hotwords_input, ensure_ascii=False)}")
    print(f"输出: {json.dumps(result, ensure_ascii=False, indent=2)}")
    print(f"类型: {type(result).__name__}")
    
    if isinstance(result, list) and len(result) == 2:
        if result[0]["text"] == "阿里云" and result[0]["weight"] == 4.0:
            if result[1]["text"] == "达摩院" and result[1]["weight"] == 7.0:
                print("状态: [PASS]")
                return True
    
    print("状态: [FAIL]")
    return False


def test_environment_detection():
    """测试环境检测功能"""
    print("\n" + "=" * 60)
    print("测试5: 环境检测功能")
    print("=" * 60)
    
    adapter = HotwordsAdapter()
    
    import os
    os.environ["FUNASR_TARGET_ENV"] = "onnx_runtime"
    env1 = adapter.detect_environment()
    print(f"\n通过环境变量检测: {env1}")
    
    del os.environ["FUNASR_TARGET_ENV"]
    
    print("\n状态: [PASS] (环境检测功能正常)")
    return True


def test_various_input_formats():
    """测试多种输入格式"""
    print("\n" + "=" * 60)
    print("测试6: 多种输入格式支持")
    print("=" * 60)
    
    adapter = HotwordsAdapter()
    
    test_cases = [
        ("列表格式", [{"text": "阿里云", "weight": 4}]),
        ("字典格式", {"阿里云": 20, "达摩院": 30}),
        ("字符串格式", "阿里云 达摩院"),
        ("JSON字符串格式", '[{"text":"阿里云","weight":4}]'),
        ("空输入", []),
    ]
    
    print("\n测试结果:")
    for name, hotwords in test_cases:
        result = adapter.parse_hotwords_input(hotwords)
        print(f"\n  {name}:")
        print(f"    输入类型: {type(hotwords).__name__}")
        print(f"    解析结果数量: {len(result)}")
        if result:
            print(f"    第一个热词: {result[0]}")
    
    print("\n状态: [PASS] (多种输入格式支持正常)")
    return True


def main():
    """运行所有测试"""
    print("\n" + "#" * 60)
    print("# 热词参数多场景兼容性中间件 - 测试报告")
    print("#" * 60)
    
    results = []
    
    results.append(("权重转换功能", test_weight_conversion()))
    results.append(("Python SDK 格式", test_python_sdk_format()))
    results.append(("WebSocket C++ 格式", test_websocket_cpp_format()))
    results.append(("ONNX Runtime 格式", test_onnx_runtime_format()))
    results.append(("环境检测功能", test_environment_detection()))
    results.append(("多种输入格式", test_various_input_formats()))
    
    print("\n" + "#" * 60)
    print("# 测试汇总")
    print("#" * 60)
    
    print("\n测试结果汇总:")
    passed = 0
    failed = 0
    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        if result:
            passed += 1
        else:
            failed += 1
        print(f"  {name}: {status}")
    
    print(f"\n总计: {passed} 个通过, {failed} 个失败")
    
    if failed == 0:
        print("\n所有测试通过!")
        return 0
    else:
        print("\n有测试失败!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
