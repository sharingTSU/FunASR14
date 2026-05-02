#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import argparse
import json
import logging
import os
from typing import List, Dict, Any, Set
from collections import Counter

from config import (
    CONFIDENCE_THRESHOLD,
    EDIT_DISTANCE_THRESHOLD,
    MIN_HOTWORD_LENGTH,
    MAX_HOTWORD_LENGTH,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_LOG_LEVEL
)
from utils import (
    load_logs,
    save_hotwords,
    extract_candidate_hotwords,
    calculate_cer,
    sequence_matcher_similarity
)


def setup_logging(level: str = DEFAULT_LOG_LEVEL):
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )


def analyze_logs(
    logs: List[Dict[str, Any]],
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    min_length: int = MIN_HOTWORD_LENGTH,
    max_length: int = MAX_HOTWORD_LENGTH,
    similarity_threshold: float = EDIT_DISTANCE_THRESHOLD
) -> Dict[str, Any]:
    logging.info(f"Starting log analysis with confidence threshold: {confidence_threshold}")
    
    low_confidence_entries = []
    corrected_entries = []
    all_candidates = []
    hotword_counter = Counter()
    
    total_entries = len(logs)
    logging.info(f"Total log entries: {total_entries}")
    
    for entry in logs:
        audio_id = entry.get('audio_id', 'unknown')
        transcript = entry.get('transcript', '')
        confidence = entry.get('confidence', 1.0)
        corrected_text = entry.get('corrected_text', None)
        
        entry_info = {
            'audio_id': audio_id,
            'transcript': transcript,
            'confidence': confidence,
            'has_correction': corrected_text is not None
        }
        
        if confidence < confidence_threshold:
            low_confidence_entries.append(entry_info)
            logging.debug(f"Low confidence entry: {audio_id} (confidence: {confidence:.4f})")
        
        if corrected_text is not None and corrected_text.strip():
            corrected_entries.append(entry_info)
            
            if confidence < confidence_threshold:
                candidates = extract_candidate_hotwords(
                    transcript, 
                    corrected_text,
                    min_length=min_length,
                    max_length=max_length,
                    similarity_threshold=similarity_threshold
                )
                
                for candidate in candidates:
                    candidate['audio_id'] = audio_id
                    candidate['original_transcript'] = transcript
                    candidate['corrected_text'] = corrected_text
                    all_candidates.append(candidate)
                    hotword_counter[candidate['corrected']] += 1
    
    unique_hotwords = list(hotword_counter.keys())
    logging.info(f"Analysis complete:")
    logging.info(f"  - Total entries: {total_entries}")
    logging.info(f"  - Low confidence entries (<{confidence_threshold}): {len(low_confidence_entries)}")
    logging.info(f"  - Entries with corrections: {len(corrected_entries)}")
    logging.info(f"  - Candidate hotword instances: {len(all_candidates)}")
    logging.info(f"  - Unique candidate hotwords: {len(unique_hotwords)}")
    
    return {
        'total_entries': total_entries,
        'low_confidence_entries': low_confidence_entries,
        'corrected_entries': corrected_entries,
        'all_candidates': all_candidates,
        'unique_hotwords': unique_hotwords,
        'hotword_counts': dict(hotword_counter.most_common())
    }


def filter_hotwords(
    hotword_counts: Dict[str, int],
    min_frequency: int = 1,
    exclude_words: Set[str] = None
) -> List[str]:
    exclude_words = exclude_words or set()
    
    filtered = []
    for word, count in hotword_counts.items():
        if count >= min_frequency and word not in exclude_words:
            filtered.append(word)
    
    logging.info(f"Filtered hotwords: {len(filtered)} (from {len(hotword_counts)})")
    return filtered


def generate_report(analysis_results: Dict[str, Any], output_path: str):
    report = {
        'summary': {
            'total_entries': analysis_results['total_entries'],
            'low_confidence_count': len(analysis_results['low_confidence_entries']),
            'corrected_entries_count': len(analysis_results['corrected_entries']),
            'candidate_instances': len(analysis_results['all_candidates']),
            'unique_hotwords': len(analysis_results['unique_hotwords'])
        },
        'hotword_frequencies': analysis_results['hotword_counts'],
        'detailed_candidates': analysis_results['all_candidates'][:100],
        'low_confidence_examples': analysis_results['low_confidence_entries'][:20]
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    logging.info(f"Analysis report saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Auto-discover hotwords from ASR logs with corrections'
    )
    parser.add_argument(
        '--logs', '-l', 
        required=True, 
        help='Path to logs.json file containing ASR history'
    )
    parser.add_argument(
        '--output-dir', '-o', 
        default=DEFAULT_OUTPUT_DIR,
        help='Output directory for results (default: ./output)'
    )
    parser.add_argument(
        '--confidence-threshold', '-c', 
        type=float, 
        default=CONFIDENCE_THRESHOLD,
        help=f'Confidence threshold for low-confidence detection (default: {CONFIDENCE_THRESHOLD})'
    )
    parser.add_argument(
        '--similarity-threshold', '-s', 
        type=float, 
        default=EDIT_DISTANCE_THRESHOLD,
        help=f'Similarity threshold for matching (default: {EDIT_DISTANCE_THRESHOLD})'
    )
    parser.add_argument(
        '--min-length', 
        type=int, 
        default=MIN_HOTWORD_LENGTH,
        help=f'Minimum hotword length (default: {MIN_HOTWORD_LENGTH})'
    )
    parser.add_argument(
        '--max-length', 
        type=int, 
        default=MAX_HOTWORD_LENGTH,
        help=f'Maximum hotword length (default: {MAX_HOTWORD_LENGTH})'
    )
    parser.add_argument(
        '--min-frequency', 
        type=int, 
        default=1,
        help='Minimum frequency for hotword inclusion (default: 1)'
    )
    parser.add_argument(
        '--log-level', 
        default=DEFAULT_LOG_LEVEL,
        help=f'Logging level (default: {DEFAULT_LOG_LEVEL})'
    )
    
    args = parser.parse_args()
    
    setup_logging(args.log_level)
    
    if not os.path.exists(args.logs):
        logging.error(f"Logs file not found: {args.logs}")
        return 1
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    logging.info(f"Loading logs from: {args.logs}")
    logs = load_logs(args.logs)
    
    analysis_results = analyze_logs(
        logs,
        confidence_threshold=args.confidence_threshold,
        min_length=args.min_length,
        max_length=args.max_length,
        similarity_threshold=args.similarity_threshold
    )
    
    filtered_hotwords = filter_hotwords(
        analysis_results['hotword_counts'],
        min_frequency=args.min_frequency
    )
    
    hotwords_path = os.path.join(args.output_dir, 'hotwords.txt')
    save_hotwords(filtered_hotwords, hotwords_path)
    logging.info(f"Hotwords saved to: {hotwords_path}")
    
    report_path = os.path.join(args.output_dir, 'analysis_report.json')
    generate_report(analysis_results, report_path)
    
    if filtered_hotwords:
        print("\nTop 20 discovered hotwords:")
        for i, (word, count) in enumerate(analysis_results['hotword_counts'].items()):
            if i >= 20:
                break
            print(f"  {i+1}. {word} (frequency: {count})")
    else:
        print("\nNo hotwords discovered. Check your logs for corrected entries.")
    
    logging.info("Auto-discovery complete!")
    return 0


if __name__ == "__main__":
    exit(main())
