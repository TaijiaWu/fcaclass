#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Label Comparison Generator
生成包含原始label、tokenized结果和FFT结果的对比文件
"""

import json
import numpy as np
import torch
from transformers import AutoTokenizer
from gliclass.data_processing import GLiClassDataset
from scipy.fftpack import fft
import pandas as pd
from pathlib import Path

def generate_label_comparison(data_path, output_path, num_samples=50):
    """
    生成label对比文件
    
    Args:
        data_path: 数据集路径
        output_path: 输出文件路径
        num_samples: 要处理的样本数量
    """
    
    print("正在加载数据...")
    
    # 加载数据
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 只取前num_samples个样本进行对比
    sample_data = data[:num_samples]
    
    print(f"准备处理 {len(sample_data)} 个样本...")
    
    # 初始化tokenizer
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    
    # 创建两个数据集实例：一个不使用FFT，一个使用FFT
    dataset_normal = GLiClassDataset(
        sample_data, 
        tokenizer, 
        max_length=256,
        problem_type='multi_label_classification',
        architecture_type='uni-encoder',
        use_fft=False
    )
    
    dataset_fft = GLiClassDataset(
        sample_data, 
        tokenizer, 
        max_length=256,
        problem_type='multi_label_classification',
        architecture_type='uni-encoder',
        use_fft=True
    )
    
    print("正在生成对比数据...")
    
    comparison_results = []
    
    for i in range(len(sample_data)):
        sample = sample_data[i]
        
        # 获取原始标签
        original_labels = sample['true_labels']
        all_labels = sample['all_labels']
        
        # 获取不使用FFT的tokenized结果
        normal_result = dataset_normal[i]
        tokenized_labels = normal_result['labels'].numpy()
        
        # 获取使用FFT的结果
        fft_result = dataset_fft[i]
        fft_labels = fft_result['labels'].numpy()
        
        # 手动计算FFT以进行验证
        manual_fft = np.abs(fft(tokenized_labels.astype(np.float64)))
        if manual_fft.max() > 0:
            manual_fft = manual_fft / manual_fft.max()
        
        # 创建对比记录
        comparison_record = {
            'sample_id': i,
            'input_text': sample['input'][:100] + '...' if len(sample['input']) > 100 else sample['input'],
            'original_true_labels': original_labels,
            'original_all_labels': all_labels,
            'tokenized_labels': tokenized_labels.tolist(),
            'fft_labels': fft_labels.tolist(),
            'manual_fft_verification': manual_fft.tolist(),
            'tokenized_sum': float(np.sum(tokenized_labels)),
            'fft_sum': float(np.sum(fft_labels)),
            'tokenized_max': float(np.max(tokenized_labels)),
            'fft_max': float(np.max(fft_labels)),
            'label_mapping': {label: idx for idx, label in enumerate(all_labels)}
        }
        
        comparison_results.append(comparison_record)
        
        if i % 10 == 0:
            print(f"  处理进度: {i+1}/{len(sample_data)}")
    
    print("正在保存结果...")
    
    # 保存为JSON格式
    json_output_path = output_path.replace('.json', '_detailed.json')
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(comparison_results, f, ensure_ascii=False, indent=2)
    
    # 创建简化的CSV格式用于快速查看
    csv_data = []
    for record in comparison_results:
        csv_row = {
            'sample_id': record['sample_id'],
            'input_text': record['input_text'],
            'true_labels_count': len(record['original_true_labels']),
            'true_labels': ', '.join(record['original_true_labels']),
            'tokenized_sum': record['tokenized_sum'],
            'fft_sum': record['fft_sum'],
            'tokenized_max': record['tokenized_max'],
            'fft_max': record['fft_max'],
            'tokenized_preview': str(record['tokenized_labels'][:5]) + '...',
            'fft_preview': str([f"{x:.3f}" for x in record['fft_labels'][:5]]) + '...'
        }
        csv_data.append(csv_row)
    
    # 保存CSV
    csv_output_path = output_path.replace('.json', '_summary.csv')
    df = pd.DataFrame(csv_data)
    df.to_csv(csv_output_path, index=False, encoding='utf-8')
    
    print(f"对比文件已生成:")
    print(f"   详细结果: {json_output_path}")
    print(f"   汇总表格: {csv_output_path}")
    
    # 打印一些统计信息
    print("\n统计信息:")
    print(f"   处理样本数: {len(comparison_results)}")
    print(f"   平均标签数: {np.mean([len(r['original_true_labels']) for r in comparison_results]):.2f}")
    print(f"   标签向量长度: {len(comparison_results[0]['tokenized_labels'])}")
    print(f"   FFT变换维度: {len(comparison_results[0]['fft_labels'])}")
    
    # 显示第一个样本的详细对比
    print("\n第一个样本的详细对比:")
    first_sample = comparison_results[0]
    print(f"   原始标签: {first_sample['original_true_labels']}")
    print(f"   Tokenized前5个值: {first_sample['tokenized_labels'][:5]}")
    print(f"   FFT后前5个值: {[f'{x:.4f}' for x in first_sample['fft_labels'][:5]]}")
    
    return json_output_path, csv_output_path

def main():
    """主函数"""
    data_path = "../dataset/fcaclass_legal_split_cases.json"
    output_path = "label_comparison_results.json"
    
    print("开始生成Label对比文件...")
    print(f"数据源: {data_path}")
    print(f"输出: {output_path}")
    
    try:
        json_file, csv_file = generate_label_comparison(
            data_path=data_path,
            output_path=output_path,
            num_samples=50  # 可以调整样本数量
        )
        
        print(f"\n任务完成!")
        print(f"查看详细结果: {json_file}")
        print(f"查看汇总表格: {csv_file}")
        
    except Exception as e:
        print(f"错误: 处理过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
