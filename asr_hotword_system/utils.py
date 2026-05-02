#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import re
import json
import math
from typing import List, Dict, Any, Tuple
from difflib import SequenceMatcher


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def edit_distance_similarity(s1: str, s2: str) -> float:
    if not s1 or not s2:
        return 0.0
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0
    distance = levenshtein_distance(s1, s2)
    return 1.0 - (distance / max_len)


def sequence_matcher_similarity(s1: str, s2: str) -> float:
    return SequenceMatcher(None, s1, s2).ratio()


def find_differences(original: str, corrected: str) -> List[Tuple[str, str, int, int]]:
    differences = []
    matcher = SequenceMatcher(None, original, corrected)
    
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'replace':
            orig_part = original[i1:i2]
            corr_part = corrected[j1:j2]
            differences.append(('replace', orig_part, corr_part, i1, i2, j1, j2))
        elif tag == 'delete':
            differences.append(('delete', original[i1:i2], '', i1, i2, j1, j1))
        elif tag == 'insert':
            differences.append(('insert', '', corrected[j1:j2], i1, i1, j1, j2))
    
    return differences


def extract_candidate_hotwords(
    transcript: str, 
    corrected_text: str, 
    min_length: int = 2,
    max_length: int = 10,
    similarity_threshold: float = 0.7
) -> List[Dict[str, Any]]:
    candidates = []
    differences = find_differences(transcript, corrected_text)
    
    for diff in differences:
        tag, orig_part, corr_part, i1, i2, j1, j2 = diff
        
        if tag == 'replace' and orig_part and corr_part:
            similarity = sequence_matcher_similarity(orig_part, corr_part)
            if similarity >= similarity_threshold:
                if min_length <= len(corr_part) <= max_length:
                    candidates.append({
                        'original': orig_part,
                        'corrected': corr_part,
                        'similarity': similarity,
                        'start_idx': j1,
                        'end_idx': j2
                    })
        elif tag == 'insert' and corr_part:
            if min_length <= len(corr_part) <= max_length:
                candidates.append({
                    'original': '',
                    'corrected': corr_part,
                    'similarity': 0.0,
                    'start_idx': j1,
                    'end_idx': j2
                })
    
    return candidates


def tokenize_chinese(text: str) -> List[str]:
    return list(text)


def calculate_cer(reference: str, hypothesis: str) -> float:
    ref_chars = tokenize_chinese(reference)
    hyp_chars = tokenize_chinese(hypothesis)
    
    m, n = len(ref_chars), len(hyp_chars)
    
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_chars[i - 1] == hyp_chars[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + 1
                )
    
    if m == 0:
        return 0.0 if n == 0 else 1.0
    
    return dp[m][n] / m


def load_logs(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, 'r', encoding='utf-8') as f:
        logs = json.load(f)
    return logs if isinstance(logs, list) else [logs]


def save_hotwords(hotwords: List[str], file_path: str):
    with open(file_path, 'w', encoding='utf-8') as f:
        for hw in hotwords:
            f.write(f"{hw}\n")


def load_hotwords(file_path: str) -> List[str]:
    hotwords = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                hotwords.append(line)
    return hotwords
