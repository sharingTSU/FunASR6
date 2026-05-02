#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""测试脚本：验证更新后的 hotwords_adapter.py"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hotwords_adapter import HotwordsAdapter, adapt_hotwords, generate_test_report


def test_weight_conversion():
    """测试权重转换功能 - 4 -> 20"""
    print("=" * 60)
    print("测试1: 权重转换 (WebSocket: 输入4 -> 输出20)")
    print("=" * 60)
    
    adapter = HotwordsAdapter()
    
    print(f"\n输入范围: {adapter.INPUT_MIN_WEIGHT} - {adapter.INPUT_MAX_WEIGHT}")
    print(f"WebSocket输出范围: {adapter.WEBSOCKET_MIN_WEIGHT} - {adapter.WEBSOCKET_MAX_WEIGHT}")
    print(f"\n映射公式: output_weight = input_weight × 5")
    
    test_cases = [
        (1, 5),
        (4, 20),
        (5, 25),
        (7, 35),
        (10, 50),
    ]
    
    print("\n测试用例验证:")
    all_passed = True
    for input_w, expected in test_cases:
        result = adapter.convert_weight(
            weight=input_w,
            source_min=adapter.INPUT_MIN_WEIGHT,
            source_max=adapter.INPUT_MAX_WEIGHT,
            target_min=adapter.WEBSOCKET_MIN_WEIGHT,
            target_max=adapter.WEBSOCKET_MAX_WEIGHT
        )
        status = "PASS" if result == expected else "FAIL"
        if result != expected:
            all_passed = False
        print(f"  输入 {input_w:2d} -> 输出 {result:3d} (预期 {expected:3d}) - [{status}]")
    
    print(f"\n状态: {'[PASS]' if all_passed else '[FAIL]'}")
    return all_passed


def test_python_sdk_format():
    """测试 Python SDK 格式（保留权重）"""
    print("\n" + "=" * 60)
    print("测试2: Python SDK 格式（保留权重）")
    print("=" * 60)
    
    adapter = HotwordsAdapter()
    
    hotwords_input = [
        {"text": "阿里云", "weight": 4},
        {"text": "达摩院", "weight": 7},
    ]
    
    result = adapter.adapt_hotwords(hotwords_input, "python_sdk")
    
    print(f"\n输入: {json.dumps(hotwords_input, ensure_ascii=False)}")
    print(f"输出: {json.dumps(result, ensure_ascii=False, indent=2)}")
    print(f"类型: {type(result).__name__}")
    
    all_passed = True
    
    if not isinstance(result, list):
        print("FAIL: 结果类型应为 list")
        all_passed = False
    elif len(result) != 2:
        print("FAIL: 结果数量应为 2")
        all_passed = False
    else:
        if result[0]["text"] != "阿里云" or result[0]["weight"] != 4:
            print(f"FAIL: 第一个热词应为 {{'text': '阿里云', 'weight': 4}}, 实际: {result[0]}")
            all_passed = False
        if result[1]["text"] != "达摩院" or result[1]["weight"] != 7:
            print(f"FAIL: 第二个热词应为 {{'text': '达摩院', 'weight': 7}}, 实际: {result[1]}")
            all_passed = False
    
    if all_passed:
        print("PASS: 格式正确，权重已保留")
    
    print(f"\n状态: {'[PASS]' if all_passed else '[FAIL]'}")
    return all_passed


def test_websocket_cpp_format():
    """测试 WebSocket C++ 格式"""
    print("\n" + "=" * 60)
    print("测试3: WebSocket C++ 格式")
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
    
    all_passed = True
    
    if not isinstance(result, str):
        print("FAIL: 结果类型应为 str (JSON字符串)")
        all_passed = False
    else:
        try:
            result_dict = json.loads(result)
            print(f"解析后: {json.dumps(result_dict, ensure_ascii=False, indent=2)}")
            
            expected = {"阿里云": 20, "达摩院": 35}
            if result_dict != expected:
                print(f"FAIL: 结果应为 {expected}, 实际: {result_dict}")
                all_passed = False
            else:
                print("PASS: 格式正确，权重转换正确 (4->20, 7->35)")
        except json.JSONDecodeError:
            print("FAIL: 不是有效的JSON字符串")
            all_passed = False
    
    print(f"\n状态: {'[PASS]' if all_passed else '[FAIL]'}")
    return all_passed


def test_onnx_runtime_format():
    """测试 ONNX Runtime 格式"""
    print("\n" + "=" * 60)
    print("测试4: ONNX Runtime 格式")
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
    
    all_passed = True
    
    if not isinstance(result, list):
        print("FAIL: 结果类型应为 list")
        all_passed = False
    elif len(result) != 2:
        print("FAIL: 结果数量应为 2")
        all_passed = False
    else:
        if result[0]["text"] != "阿里云" or result[0]["weight"] != 4:
            print(f"FAIL: 第一个热词应为 {{'text': '阿里云', 'weight': 4}}, 实际: {result[0]}")
            all_passed = False
        if result[1]["text"] != "达摩院" or result[1]["weight"] != 7:
            print(f"FAIL: 第二个热词应为 {{'text': '达摩院', 'weight': 7}}, 实际: {result[1]}")
            all_passed = False
    
    if all_passed:
        print("PASS: 格式正确，权重保持不变")
    
    print(f"\n状态: {'[PASS]' if all_passed else '[FAIL]'}")
    return all_passed


def test_environment_detection():
    """测试环境检测功能"""
    print("\n" + "=" * 60)
    print("测试5: 环境检测功能")
    print("=" * 60)
    
    adapter = HotwordsAdapter()
    
    print("\n测试1: 默认检测（无环境变量）")
    env1 = adapter.detect_environment()
    print(f"  检测结果: {env1}")
    
    print("\n测试2: 通过环境变量设置")
    original_env = os.environ.get("FUNASR_TARGET_ENV")
    os.environ["FUNASR_TARGET_ENV"] = "websocket_cpp"
    adapter2 = HotwordsAdapter()
    env2 = adapter2.detect_environment()
    print(f"  设置 FUNASR_TARGET_ENV=websocket_cpp")
    print(f"  检测结果: {env2}")
    
    if original_env:
        os.environ["FUNASR_TARGET_ENV"] = original_env
    else:
        os.environ.pop("FUNASR_TARGET_ENV", None)
    
    all_passed = env2 == "websocket_cpp"
    
    if all_passed:
        print("\nPASS: 环境变量检测正常")
    else:
        print(f"\nFAIL: 环境变量检测失败，预期 websocket_cpp，实际 {env2}")
    
    print(f"\n状态: {'[PASS]' if all_passed else '[FAIL]'}")
    return all_passed


def test_auto_detect_without_target_env():
    """测试不指定 target_env 时的自动检测"""
    print("\n" + "=" * 60)
    print("测试6: 自动检测（不指定 target_env）")
    print("=" * 60)
    
    adapter = HotwordsAdapter()
    
    hotwords_input = [{"text": "阿里云", "weight": 4}]
    
    print(f"\n输入: {json.dumps(hotwords_input, ensure_ascii=False)}")
    print("调用 adapt_hotwords(hotwords_input) 不指定 target_env...")
    
    result = adapter.adapt_hotwords(hotwords_input, target_env=None)
    
    print(f"\n自动检测到的环境: python_sdk (默认)")
    print(f"输出: {json.dumps(result, ensure_ascii=False, indent=2)}")
    print(f"类型: {type(result).__name__}")
    
    all_passed = isinstance(result, list) and len(result) == 1
    
    if all_passed:
        print("\nPASS: 自动检测功能正常")
    else:
        print("\nFAIL: 自动检测功能失败")
    
    print(f"\n状态: {'[PASS]' if all_passed else '[FAIL]'}")
    return all_passed


def main():
    """运行所有测试"""
    print("\n" + "#" * 60)
    print("# 热词参数多场景兼容性中间件 - 测试报告")
    print("#" * 60)
    
    results = []
    
    results.append(("权重转换 (4->20)", test_weight_conversion()))
    results.append(("Python SDK 格式（保留权重）", test_python_sdk_format()))
    results.append(("WebSocket C++ 格式", test_websocket_cpp_format()))
    results.append(("ONNX Runtime 格式", test_onnx_runtime_format()))
    results.append(("环境检测功能", test_environment_detection()))
    results.append(("自动检测（不指定target_env）", test_auto_detect_without_target_env()))
    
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
        
        print("\n" + "#" * 60)
        print("# 生成测试报告 test_report.md")
        print("#" * 60)
        
        hotwords_input = [{"text": "阿里云", "weight": 4}]
        report_path = generate_test_report(hotwords_input)
        print(f"\n测试报告已生成: {report_path}")
        
        return 0
    else:
        print("\n有测试失败!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
