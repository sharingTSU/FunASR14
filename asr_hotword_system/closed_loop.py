#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import argparse
import json
import logging
import os
import requests
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path

from config import (
    CONFIDENCE_THRESHOLD,
    DEFAULT_FUNASR_API_ENDPOINT,
    DEFAULT_ITERATIONS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_LOG_LEVEL
)
from utils import (
    load_logs,
    load_hotwords,
    save_hotwords,
    calculate_cer,
    sequence_matcher_similarity
)


@dataclass
class RecognitionResult:
    audio_id: str
    original_transcript: str
    original_confidence: float
    new_transcript: str
    new_confidence: float
    reference: Optional[str]
    original_cer: Optional[float]
    new_cer: Optional[float]
    hotwords_used: List[str]
    iteration: int


@dataclass
class IterationStats:
    iteration: int
    total_samples: int
    avg_original_cer: float
    avg_new_cer: float
    cer_improvement: float
    samples_improved: int
    samples_worsened: int
    samples_unchanged: int
    hotwords_count: int


def setup_logging(level: str = DEFAULT_LOG_LEVEL):
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )


class FunASRClient:
    def __init__(self, api_endpoint: str):
        self.api_endpoint = api_endpoint
        self.session = requests.Session()
    
    def recognize(self, audio_path: str, hotwords: List[str] = None) -> Dict[str, Any]:
        hotwords_str = " ".join(hotwords) if hotwords else ""
        
        try:
            with open(audio_path, 'rb') as f:
                files = {'audio': f}
                data = {}
                if hotwords_str:
                    data['hotwords'] = hotwords_str
                
                response = self.session.post(
                    self.api_endpoint,
                    files=files,
                    data=data,
                    timeout=60
                )
                response.raise_for_status()
                return response.json()
        except requests.exceptions.RequestException as e:
            logging.error(f"API request failed: {e}")
            return {'error': str(e)}
    
    def recognize_from_bytes(self, audio_bytes: bytes, hotwords: List[str] = None) -> Dict[str, Any]:
        hotwords_str = " ".join(hotwords) if hotwords else ""
        
        try:
            files = {'audio': ('audio.wav', audio_bytes)}
            data = {}
            if hotwords_str:
                data['hotwords'] = hotwords_str
            
            response = self.session.post(
                self.api_endpoint,
                files=files,
                data=data,
                timeout=60
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logging.error(f"API request failed: {e}")
            return {'error': str(e)}
    
    def close(self):
        self.session.close()


class LocalFunASRRecognizer:
    def __init__(self, model_name: str = "paraformer-zh", device: str = "cpu"):
        try:
            from funasr import AutoModel
            self.model = AutoModel(model=model_name, device=device)
            self.model_name = model_name
            self.device = device
            self.use_local = True
            logging.info(f"Local FunASR model loaded: {model_name} on {device}")
        except ImportError:
            logging.warning("FunASR not installed. Using API mode only.")
            self.use_local = False
    
    def recognize(self, audio_path: str, hotwords: List[str] = None) -> Dict[str, Any]:
        if not self.use_local:
            return {'error': 'Local model not available'}
        
        try:
            hotwords_str = " ".join(hotwords) if hotwords else None
            
            result = self.model.generate(
                input=audio_path,
                hotword=hotwords_str
            )
            
            if result and isinstance(result, list) and len(result) > 0:
                text = result[0].get('text', '')
                confidence = result[0].get('confidence', 1.0)
                return {
                    'text': text,
                    'confidence': confidence,
                    'raw_result': result
                }
            return {'text': '', 'confidence': 0.0, 'error': 'Empty result'}
        except Exception as e:
            logging.error(f"Local recognition failed: {e}")
            return {'error': str(e)}


def process_single_audio(
    audio_id: str,
    audio_path: str,
    original_transcript: str,
    original_confidence: float,
    reference: Optional[str],
    hotwords: List[str],
    iteration: int,
    recognizer
) -> RecognitionResult:
    result = recognizer.recognize(audio_path, hotwords)
    
    if 'error' in result:
        return RecognitionResult(
            audio_id=audio_id,
            original_transcript=original_transcript,
            original_confidence=original_confidence,
            new_transcript=original_transcript,
            new_confidence=original_confidence,
            reference=reference,
            original_cer=calculate_cer(reference, original_transcript) if reference else None,
            new_cer=None,
            hotwords_used=hotwords,
            iteration=iteration
        )
    
    new_transcript = result.get('text', '')
    new_confidence = result.get('confidence', 1.0)
    
    original_cer = calculate_cer(reference, original_transcript) if reference else None
    new_cer = calculate_cer(reference, new_transcript) if reference else None
    
    return RecognitionResult(
        audio_id=audio_id,
        original_transcript=original_transcript,
        original_confidence=original_confidence,
        new_transcript=new_transcript,
        new_confidence=new_confidence,
        reference=reference,
        original_cer=original_cer,
        new_cer=new_cer,
        hotwords_used=hotwords,
        iteration=iteration
    )


def calculate_iteration_stats(
    results: List[RecognitionResult],
    iteration: int,
    hotwords_count: int
) -> IterationStats:
    total_samples = len(results)
    
    valid_results = [r for r in results if r.original_cer is not None and r.new_cer is not None]
    
    if not valid_results:
        return IterationStats(
            iteration=iteration,
            total_samples=total_samples,
            avg_original_cer=0.0,
            avg_new_cer=0.0,
            cer_improvement=0.0,
            samples_improved=0,
            samples_worsened=0,
            samples_unchanged=0,
            hotwords_count=hotwords_count
        )
    
    avg_original_cer = sum(r.original_cer for r in valid_results) / len(valid_results)
    avg_new_cer = sum(r.new_cer for r in valid_results) / len(valid_results)
    
    samples_improved = sum(1 for r in valid_results if r.new_cer < r.original_cer)
    samples_worsened = sum(1 for r in valid_results if r.new_cer > r.original_cer)
    samples_unchanged = sum(1 for r in valid_results if r.new_cer == r.original_cer)
    
    cer_improvement = avg_original_cer - avg_new_cer if avg_original_cer > 0 else 0.0
    
    return IterationStats(
        iteration=iteration,
        total_samples=total_samples,
        avg_original_cer=avg_original_cer,
        avg_new_cer=avg_new_cer,
        cer_improvement=cer_improvement,
        samples_improved=samples_improved,
        samples_worsened=samples_worsened,
        samples_unchanged=samples_unchanged,
        hotwords_count=hotwords_count
    )


def extract_new_hotwords_from_results(
    results: List[RecognitionResult],
    min_similarity: float = 0.7
) -> List[str]:
    new_hotwords = set()
    
    for result in results:
        if result.reference and result.new_transcript != result.reference:
            from utils import extract_candidate_hotwords
            candidates = extract_candidate_hotwords(
                result.new_transcript,
                result.reference,
                similarity_threshold=min_similarity
            )
            for candidate in candidates:
                new_hotwords.add(candidate['corrected'])
    
    return list(new_hotwords)


def run_closed_loop(
    logs: List[Dict[str, Any]],
    audio_dir: str,
    initial_hotwords: List[str],
    iterations: int,
    recognizer,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    output_dir: str = DEFAULT_OUTPUT_DIR
) -> Dict[str, Any]:
    all_results = []
    iteration_stats = []
    current_hotwords = set(initial_hotwords)
    
    target_entries = [
        entry for entry in logs
        if entry.get('confidence', 1.0) < confidence_threshold or entry.get('corrected_text')
    ]
    
    logging.info(f"Found {len(target_entries)} entries to process (low confidence or with corrections)")
    
    for iteration in range(1, iterations + 1):
        logging.info(f"\n{'='*50}")
        logging.info(f"Starting iteration {iteration}/{iterations}")
        logging.info(f"Current hotwords count: {len(current_hotwords)}")
        logging.info(f"{'='*50}")
        
        iteration_results = []
        hotwords_list = list(current_hotwords)
        
        for idx, entry in enumerate(target_entries):
            audio_id = entry.get('audio_id', f'unknown_{idx}')
            original_transcript = entry.get('transcript', '')
            original_confidence = entry.get('confidence', 1.0)
            corrected_text = entry.get('corrected_text', None)
            
            audio_path = os.path.join(audio_dir, f"{audio_id}.wav")
            if not os.path.exists(audio_path):
                audio_path = os.path.join(audio_dir, audio_id)
            
            if not os.path.exists(audio_path):
                logging.warning(f"Audio file not found: {audio_path}, skipping")
                continue
            
            logging.info(f"[{idx+1}/{len(target_entries)}] Processing: {audio_id}")
            
            result = process_single_audio(
                audio_id=audio_id,
                audio_path=audio_path,
                original_transcript=original_transcript,
                original_confidence=original_confidence,
                reference=corrected_text,
                hotwords=hotwords_list,
                iteration=iteration,
                recognizer=recognizer
            )
            
            iteration_results.append(result)
            all_results.append(result)
            
            if result.new_cer is not None and result.original_cer is not None:
                improvement = result.original_cer - result.new_cer
                if improvement > 0:
                    logging.info(f"  Improved: CER {result.original_cer:.4f} -> {result.new_cer:.4f} ({improvement:.4f})")
                elif improvement < 0:
                    logging.info(f"  Worsened: CER {result.original_cer:.4f} -> {result.new_cer:.4f} ({improvement:.4f})")
                else:
                    logging.info(f"  Unchanged: CER {result.original_cer:.4f}")
        
        stats = calculate_iteration_stats(
            iteration_results,
            iteration,
            len(current_hotwords)
        )
        iteration_stats.append(stats)
        
        logging.info(f"\nIteration {iteration} Summary:")
        logging.info(f"  Average CER (original): {stats.avg_original_cer:.4f}")
        logging.info(f"  Average CER (new): {stats.avg_new_cer:.4f}")
        logging.info(f"  CER Improvement: {stats.cer_improvement:.4f}")
        logging.info(f"  Samples improved: {stats.samples_improved}")
        logging.info(f"  Samples worsened: {stats.samples_worsened}")
        logging.info(f"  Samples unchanged: {stats.samples_unchanged}")
        
        if iteration < iterations:
            new_hotwords = extract_new_hotwords_from_results(iteration_results)
            if new_hotwords:
                current_hotwords.update(new_hotwords)
                logging.info(f"  Discovered {len(new_hotwords)} new hotwords for next iteration")
            else:
                logging.info("  No new hotwords discovered")
    
    final_report = {
        'iterations': iterations,
        'final_hotwords': list(current_hotwords),
        'iteration_stats': [
            {
                'iteration': s.iteration,
                'total_samples': s.total_samples,
                'avg_original_cer': s.avg_original_cer,
                'avg_new_cer': s.avg_new_cer,
                'cer_improvement': s.cer_improvement,
                'samples_improved': s.samples_improved,
                'samples_worsened': s.samples_worsened,
                'samples_unchanged': s.samples_unchanged,
                'hotwords_count': s.hotwords_count
            }
            for s in iteration_stats
        ],
        'detailed_results': [
            {
                'audio_id': r.audio_id,
                'original_transcript': r.original_transcript,
                'original_confidence': r.original_confidence,
                'new_transcript': r.new_transcript,
                'new_confidence': r.new_confidence,
                'reference': r.reference,
                'original_cer': r.original_cer,
                'new_cer': r.new_cer,
                'iteration': r.iteration
            }
            for r in all_results
        ]
    }
    
    if iteration_stats:
        first_stats = iteration_stats[0]
        last_stats = iteration_stats[-1]
        total_improvement = first_stats.avg_original_cer - last_stats.avg_new_cer
        
        logging.info(f"\n{'='*50}")
        logging.info("FINAL SUMMARY")
        logging.info(f"{'='*50}")
        logging.info(f"Initial average CER: {first_stats.avg_original_cer:.4f}")
        logging.info(f"Final average CER: {last_stats.avg_new_cer:.4f}")
        logging.info(f"Total CER improvement: {total_improvement:.4f} ({(total_improvement/first_stats.avg_original_cer*100):.2f}%)")
        logging.info(f"Final hotwords count: {len(current_hotwords)}")
        
        final_report['overall_improvement'] = {
            'initial_cer': first_stats.avg_original_cer,
            'final_cer': last_stats.avg_new_cer,
            'total_improvement': total_improvement,
            'improvement_percent': (total_improvement / first_stats.avg_original_cer * 100) if first_stats.avg_original_cer > 0 else 0
        }
    
    return final_report


def main():
    parser = argparse.ArgumentParser(
        description='Closed-loop hotword optimization system'
    )
    parser.add_argument(
        '--logs', '-l', 
        required=True, 
        help='Path to logs.json file containing ASR history'
    )
    parser.add_argument(
        '--audio-dir', '-a', 
        required=True,
        help='Directory containing audio files'
    )
    parser.add_argument(
        '--hotwords', '-hw',
        help='Path to hotwords.txt file (optional, will use auto-discovered if not provided)'
    )
    parser.add_argument(
        '--output-dir', '-o', 
        default=DEFAULT_OUTPUT_DIR,
        help='Output directory for results (default: ./output)'
    )
    parser.add_argument(
        '--iterations', '-i', 
        type=int,
        default=DEFAULT_ITERATIONS,
        help=f'Number of iterations (default: {DEFAULT_ITERATIONS})'
    )
    parser.add_argument(
        '--api-endpoint', 
        default=DEFAULT_FUNASR_API_ENDPOINT,
        help=f'FunASR API endpoint (default: {DEFAULT_FUNASR_API_ENDPOINT})'
    )
    parser.add_argument(
        '--use-local-model',
        action='store_true',
        help='Use local FunASR model instead of API'
    )
    parser.add_argument(
        '--model-name',
        default='paraformer-zh',
        help='Model name for local recognition (default: paraformer-zh)'
    )
    parser.add_argument(
        '--device',
        default='cpu',
        help='Device for local model (default: cpu)'
    )
    parser.add_argument(
        '--confidence-threshold', '-c', 
        type=float, 
        default=CONFIDENCE_THRESHOLD,
        help=f'Confidence threshold (default: {CONFIDENCE_THRESHOLD})'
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
    
    if not os.path.exists(args.audio_dir):
        logging.error(f"Audio directory not found: {args.audio_dir}")
        return 1
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    logging.info(f"Loading logs from: {args.logs}")
    logs = load_logs(args.logs)
    
    initial_hotwords = []
    if args.hotwords and os.path.exists(args.hotwords):
        initial_hotwords = load_hotwords(args.hotwords)
        logging.info(f"Loaded {len(initial_hotwords)} initial hotwords from: {args.hotwords}")
    
    if args.use_local_model:
        logging.info(f"Using local FunASR model: {args.model_name} on {args.device}")
        recognizer = LocalFunASRRecognizer(
            model_name=args.model_name,
            device=args.device
        )
    else:
        logging.info(f"Using FunASR API endpoint: {args.api_endpoint}")
        recognizer = FunASRClient(api_endpoint=args.api_endpoint)
    
    try:
        final_report = run_closed_loop(
            logs=logs,
            audio_dir=args.audio_dir,
            initial_hotwords=initial_hotwords,
            iterations=args.iterations,
            recognizer=recognizer,
            confidence_threshold=args.confidence_threshold,
            output_dir=args.output_dir
        )
        
        report_path = os.path.join(args.output_dir, 'closed_loop_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(final_report, f, ensure_ascii=False, indent=2)
        logging.info(f"Closed loop report saved to: {report_path}")
        
        final_hotwords_path = os.path.join(args.output_dir, 'final_hotwords.txt')
        save_hotwords(final_report['final_hotwords'], final_hotwords_path)
        logging.info(f"Final hotwords saved to: {final_hotwords_path}")
        
    finally:
        if hasattr(recognizer, 'close'):
            recognizer.close()
    
    logging.info("Closed loop optimization complete!")
    return 0


if __name__ == "__main__":
    exit(main())
