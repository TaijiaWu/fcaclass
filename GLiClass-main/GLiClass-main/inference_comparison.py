#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型推理对比脚本
比较FFT和非FFT模型的推理结果
"""

import json
import torch
import numpy as np
from transformers import AutoTokenizer
from gliclass import GLiClassModel, ZeroShotClassificationPipeline
import argparse
from pathlib import Path
import pandas as pd

class ModelInferenceComparison:
    def __init__(self, model_path_normal, model_path_fft, device='cpu'):
        """
        初始化模型对比器
        
        Args:
            model_path_normal: 非FFT模型路径
            model_path_fft: FFT模型路径  
            device: 运行设备
        """
        self.device = device
        self.model_path_normal = model_path_normal
        self.model_path_fft = model_path_fft
        
        print("正在加载模型...")
        
        # 加载非FFT模型
        print("加载非FFT模型...")
        self.model_normal = GLiClassModel.from_pretrained(model_path_normal)
        self.tokenizer_normal = AutoTokenizer.from_pretrained(model_path_normal)
        self.model_normal.to(device)
        self.model_normal.eval()
        
        # 加载FFT模型
        print("加载FFT模型...")
        self.model_fft = GLiClassModel.from_pretrained(model_path_fft)
        self.tokenizer_fft = AutoTokenizer.from_pretrained(model_path_fft)
        self.model_fft.to(device)
        self.model_fft.eval()
        
        # 创建推理管道
        self.pipeline_normal = ZeroShotClassificationPipeline(
            self.model_normal, 
            self.tokenizer_normal, 
            classification_type='multi-label',
            device=device,
            progress_bar=False
        )
        
        self.pipeline_fft = ZeroShotClassificationPipeline(
            self.model_fft, 
            self.tokenizer_fft, 
            classification_type='multi-label',
            device=device,
            progress_bar=False
        )
        
        print("模型加载完成!")
    
    def single_inference(self, text, labels, threshold=0.5):
        """
        对单个文本进行推理对比
        
        Args:
            text: 输入文本
            labels: 候选标签列表
            threshold: 分类阈值
            
        Returns:
            dict: 包含两个模型结果的字典
        """
        print(f"\n开始推理...")
        print(f"输入文本: {text[:100]}{'...' if len(text) > 100 else ''}")
        print(f"候选标签: {labels}")
        
        # 非FFT模型推理
        with torch.no_grad():
            results_normal = self.pipeline_normal(text, labels, threshold=threshold)[0]
        
        # FFT模型推理
        with torch.no_grad():
            results_fft = self.pipeline_fft(text, labels, threshold=threshold)[0]
        
        # 整理结果
        comparison_result = {
            'input_text': text,
            'candidate_labels': labels,
            'threshold': threshold,
            'normal_model': {
                'predictions': results_normal,
                'predicted_labels': [r['label'] for r in results_normal],
                'scores': [r['score'] for r in results_normal],
                'num_predictions': len(results_normal)
            },
            'fft_model': {
                'predictions': results_fft,
                'predicted_labels': [r['label'] for r in results_fft],
                'scores': [r['score'] for r in results_fft],
                'num_predictions': len(results_fft)
            }
        }
        
        return comparison_result
    
    def batch_inference(self, data_list, threshold=0.5):
        """
        批量推理对比
        
        Args:
            data_list: 包含text和labels的数据列表
            threshold: 分类阈值
            
        Returns:
            list: 批量推理结果
        """
        print(f"\n开始批量推理 ({len(data_list)} 个样本)...")
        
        results = []
        for i, data in enumerate(data_list):
            print(f"  处理进度: {i+1}/{len(data_list)}")
            
            result = self.single_inference(
                data['text'], 
                data['labels'], 
                threshold
            )
            results.append(result)
        
        return results
    
    def compare_and_display(self, result):
        """
        比较并显示单个推理结果
        
        Args:
            result: single_inference的返回结果
        """
        print("\n" + "="*80)
        print("推理结果对比")
        print("="*80)
        
        print(f"\n输入文本: {result['input_text']}")
        print(f"候选标签: {result['candidate_labels']}")
        print(f"分类阈值: {result['threshold']}")
        
        print("\n非FFT模型结果:")
        normal_preds = result['normal_model']['predictions']
        if normal_preds:
            for pred in normal_preds:
                print(f"  + {pred['label']}: {pred['score']:.4f}")
        else:
            print("  (无预测结果)")
        
        print("\nFFT模型结果:")
        fft_preds = result['fft_model']['predictions']
        if fft_preds:
            for pred in fft_preds:
                print(f"  + {pred['label']}: {pred['score']:.4f}")
        else:
            print("  (无预测结果)")
        
        # 分析差异
        normal_labels = set(result['normal_model']['predicted_labels'])
        fft_labels = set(result['fft_model']['predicted_labels'])
        
        print("\n结果分析:")
        print(f"  非FFT模型预测数量: {result['normal_model']['num_predictions']}")
        print(f"  FFT模型预测数量: {result['fft_model']['num_predictions']}")
        
        common_labels = normal_labels & fft_labels
        normal_only = normal_labels - fft_labels
        fft_only = fft_labels - normal_labels
        
        print(f"  共同预测标签: {list(common_labels) if common_labels else '无'}")
        print(f"  仅非FFT预测: {list(normal_only) if normal_only else '无'}")
        print(f"  仅FFT预测: {list(fft_only) if fft_only else '无'}")
        
        # 计算一致性
        if result['normal_model']['num_predictions'] > 0 or result['fft_model']['num_predictions'] > 0:
            jaccard_similarity = len(common_labels) / len(normal_labels | fft_labels)
            print(f"  预测一致性 (Jaccard): {jaccard_similarity:.4f}")
    
    def save_batch_results(self, results, output_path):
        """
        保存批量推理结果
        
        Args:
            results: 批量推理结果
            output_path: 输出文件路径
        """
        print(f"\n保存结果到: {output_path}")
        
        # 保存详细JSON结果
        json_path = output_path.replace('.csv', '_detailed.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # 创建CSV汇总
        csv_data = []
        for i, result in enumerate(results):
            csv_row = {
                'sample_id': i,
                'input_text': result['input_text'][:100] + ('...' if len(result['input_text']) > 100 else ''),
                'candidate_labels_count': len(result['candidate_labels']),
                'normal_predictions_count': result['normal_model']['num_predictions'],
                'fft_predictions_count': result['fft_model']['num_predictions'],
                'normal_predicted_labels': ', '.join(result['normal_model']['predicted_labels']),
                'fft_predicted_labels': ', '.join(result['fft_model']['predicted_labels']),
                'normal_avg_score': np.mean(result['normal_model']['scores']) if result['normal_model']['scores'] else 0,
                'fft_avg_score': np.mean(result['fft_model']['scores']) if result['fft_model']['scores'] else 0,
            }
            
            # 计算一致性
            normal_labels = set(result['normal_model']['predicted_labels'])
            fft_labels = set(result['fft_model']['predicted_labels'])
            if normal_labels or fft_labels:
                jaccard = len(normal_labels & fft_labels) / len(normal_labels | fft_labels)
            else:
                jaccard = 1.0  # 都没有预测的情况下认为一致
            csv_row['jaccard_similarity'] = jaccard
            
            csv_data.append(csv_row)
        
        # 保存CSV
        df = pd.DataFrame(csv_data)
        df.to_csv(output_path, index=False, encoding='utf-8')
        
        print(f"  详细结果: {json_path}")
        print(f"  汇总表格: {output_path}")
        
        # 打印统计信息
        avg_jaccard = df['jaccard_similarity'].mean()
        print(f"\n批量推理统计:")
        print(f"  平均一致性: {avg_jaccard:.4f}")
        print(f"  非FFT平均预测数: {df['normal_predictions_count'].mean():.2f}")
        print(f"  FFT平均预测数: {df['fft_predictions_count'].mean():.2f}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='GLiClass模型推理对比')
    parser.add_argument('--normal_model', type=str, 
                       default='models/legal_classifier_bert/checkpoint-14835',
                       help='非FFT模型路径')
    parser.add_argument('--fft_model', type=str,
                       default='models/legal_classifier_bert_fft/checkpoint-14835', 
                       help='FFT模型路径')
    parser.add_argument('--device', type=str, default='cpu',
                       help='运行设备 (cpu/cuda)')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='分类阈值')
    parser.add_argument('--mode', type=str, choices=['single', 'batch', 'demo'],
                       default='demo', help='运行模式')
    parser.add_argument('--input_file', type=str,
                       help='批量推理输入文件 (JSON格式)')
    parser.add_argument('--output_file', type=str, 
                       default='inference_comparison_results.csv',
                       help='输出文件路径')
    
    args = parser.parse_args()
    
    print("GLiClass模型推理对比工具")
    print(f"非FFT模型: {args.normal_model}")
    print(f"FFT模型: {args.fft_model}")
    print(f"运行设备: {args.device}")
    
    # 检查模型文件是否存在
    if not Path(args.normal_model).exists():
        print(f"错误: 非FFT模型路径不存在: {args.normal_model}")
        return
    
    if not Path(args.fft_model).exists():
        print(f"错误: FFT模型路径不存在: {args.fft_model}")
        return
    
    # 初始化推理器
    comparator = ModelInferenceComparison(
        args.normal_model, 
        args.fft_model, 
        args.device
    )
    
    if args.mode == 'demo':
        # 演示模式 - 使用预设的法律案例
        demo_cases = [
            {
                'text': '我在工作中受伤了，公司不承认工伤，我该怎么办？',
                'labels': ['劳动争议', '工伤认定', '人身损害赔偿', '社会保险', '民事诉讼']
            },
            {
                'text': '我和妻子想离婚，有一个孩子和一套房产，应该怎么分割？',
                'labels': ['离婚程序', '子女抚养权和监护权', '婚姻财产分割', '房产归属', '民事诉讼']
            },
            {
                'text': '我被车撞了，对方是酒驾，我应该要求什么赔偿？',
                'labels': ['交通事故责任', '人身损害赔偿', '酒驾处罚', '保险理赔', '刑事责任']
            }
        ]
        
        print(f"\n演示模式 - 处理 {len(demo_cases)} 个预设案例")
        
        for i, case in enumerate(demo_cases):
            print(f"\n{'='*60}")
            print(f"演示案例 {i+1}")
            result = comparator.single_inference(
                case['text'], 
                case['labels'], 
                args.threshold
            )
            comparator.compare_and_display(result)
    
    elif args.mode == 'single':
        # 单个推理模式 - 交互式输入
        print("\n单个推理模式")
        text = input("请输入要分类的文本: ")
        labels_input = input("请输入候选标签 (逗号分隔): ")
        labels = [label.strip() for label in labels_input.split(',')]
        
        result = comparator.single_inference(text, labels, args.threshold)
        comparator.compare_and_display(result)
    
    elif args.mode == 'batch':
        # 批量推理模式
        if not args.input_file:
            print("错误: 批量模式需要指定输入文件 --input_file")
            return
        
        if not Path(args.input_file).exists():
            print(f"错误: 输入文件不存在: {args.input_file}")
            return
        
        print(f"\n批量推理模式")
        print(f"输入文件: {args.input_file}")
        
        # 加载数据
        with open(args.input_file, 'r', encoding='utf-8') as f:
            data_list = json.load(f)
        
        # 执行批量推理
        results = comparator.batch_inference(data_list, args.threshold)
        
        # 保存结果
        comparator.save_batch_results(results, args.output_file)
    
    print(f"\n推理完成!")

if __name__ == "__main__":
    main()
