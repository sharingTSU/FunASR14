#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

"""
纠错闭环与脚本热词自动发现系统
================================

这个系统包含：
1. auto_discover.py - 自动从ASR日志中发现候选热词
2. closed_loop.py - 热词验证和多轮迭代优化
3. utils.py - 核心工具函数（编辑距离、CER计算等）
4. config.py - 配置参数

使用方法：
1. 自动发现热词：
   python auto_discover.py --logs logs.json --output-dir ./output

2. 闭环优化：
   python closed_loop.py --logs logs.json --audio-dir ./audio --output-dir ./output
"""

__version__ = "1.0.0"
