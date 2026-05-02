#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import unittest
from utils import (
    levenshtein_distance,
    edit_distance_similarity,
    sequence_matcher_similarity,
    find_differences,
    extract_candidate_hotwords,
    calculate_cer,
    tokenize_chinese
)


class TestUtils(unittest.TestCase):
    
    def test_levenshtein_distance(self):
        self.assertEqual(levenshtein_distance("", ""), 0)
        self.assertEqual(levenshtein_distance("a", ""), 1)
        self.assertEqual(levenshtein_distance("", "a"), 1)
        self.assertEqual(levenshtein_distance("阿里云", "阿里晕"), 1)
        self.assertEqual(levenshtein_distance("深度学习", "深度学西"), 1)
        self.assertEqual(levenshtein_distance("abc", "def"), 3)
    
    def test_edit_distance_similarity(self):
        self.assertAlmostEqual(edit_distance_similarity("阿里云", "阿里云"), 1.0)
        self.assertAlmostEqual(edit_distance_similarity("阿里云", "阿里晕"), 2/3, places=2)
        self.assertAlmostEqual(edit_distance_similarity("", ""), 1.0)
        self.assertAlmostEqual(edit_distance_similarity("a", ""), 0.0)
    
    def test_sequence_matcher_similarity(self):
        self.assertAlmostEqual(sequence_matcher_similarity("阿里云", "阿里云"), 1.0)
        similarity = sequence_matcher_similarity("阿里云", "阿里晕")
        self.assertGreater(similarity, 0.6)
    
    def test_find_differences(self):
        original = "阿里晕是国内知名的云服务商"
        corrected = "阿里云是国内知名的云服务商"
        
        differences = find_differences(original, corrected)
        self.assertGreater(len(differences), 0)
        
        replace_diffs = [d for d in differences if d[0] == 'replace']
        self.assertEqual(len(replace_diffs), 1)
        self.assertEqual(replace_diffs[0][1], "晕")
        self.assertEqual(replace_diffs[0][2], "云")
    
    def test_extract_candidate_hotwords(self):
        transcript = "阿里晕是国内知名的云服务商"
        corrected = "阿里云是国内知名的云服务商"
        
        candidates = extract_candidate_hotwords(
            transcript, corrected,
            min_length=1, max_length=10,
            similarity_threshold=0.5
        )
        
        self.assertGreater(len(candidates), 0)
        
        found_aliyun = False
        for candidate in candidates:
            if candidate['corrected'] == "云":
                found_aliyun = True
                self.assertEqual(candidate['original'], "晕")
        
        self.assertTrue(found_aliyun)
    
    def test_calculate_cer(self):
        reference = "阿里云是国内知名的云服务商"
        hypothesis_same = "阿里云是国内知名的云服务商"
        hypothesis_one_error = "阿里晕是国内知名的云服务商"
        hypothesis_more_errors = "阿里晕是过内知名的云服务"
        
        self.assertAlmostEqual(calculate_cer(reference, hypothesis_same), 0.0)
        
        cer_one_error = calculate_cer(reference, hypothesis_one_error)
        self.assertGreater(cer_one_error, 0.0)
        self.assertLess(cer_one_error, 0.2)
        
        cer_more_errors = calculate_cer(reference, hypothesis_more_errors)
        self.assertGreater(cer_more_errors, cer_one_error)
    
    def test_tokenize_chinese(self):
        text = "阿里云"
        tokens = tokenize_chinese(text)
        self.assertEqual(tokens, ["阿", "里", "云"])
        
        text_mixed = "阿里云AI"
        tokens_mixed = tokenize_chinese(text_mixed)
        self.assertEqual(len(tokens_mixed), 5)
    
    def test_extract_candidate_hotwords_with_length_filter(self):
        transcript = "今天我们来学习深度学西的基础知识"
        corrected = "今天我们来学习深度学习的基础知识"
        
        candidates = extract_candidate_hotwords(
            transcript, corrected,
            min_length=2, max_length=10,
            similarity_threshold=0.7
        )
        
        found_deep_learning = False
        for candidate in candidates:
            if candidate['corrected'] == "学习":
                found_deep_learning = True
        
        self.assertTrue(found_deep_learning)


if __name__ == "__main__":
    unittest.main()
