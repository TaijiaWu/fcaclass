import json
import re
from collections import Counter

def process_legal_cases(input_file, output_file):
    # 读取原始JSON数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    all_case_types = []  # 存储所有案件类型用于统计
    numw=0
    # 处理每条数据
    for item in data:
        output_text = item.get("output", "")
        case_types = []
        
        # 分割output文本并按行处理
        lines = output_text.strip().split('\n')
        for line in lines:
            if '、' in line:  # 检查是否包含案件类型分隔符
                # 提取冒号前的案件类型
                case_type = line.split('：')[0].strip()
                
                """ 从单个字符串中提取案件类型
                输入："1、宅基地使用权" -> 输出："宅基地使用权"
                """
                # 匹配模式：数字+顿号+案件类型
                match = re.search(r'\d+[、]\s*(.+)', case_type)
                if match:
                    case_type=match.group(1).strip()
                
                case_types.append(case_type)
                all_case_types.append(case_type)
        # 添加class字段
        item["true_labels"] = case_types
    
    # # 统计所有案件类型
    type_counter = Counter(all_case_types)
    
    # 保存处理后的数据
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    # 保存统计结果
    stats_file = output_file.replace('.json', '_stats.json')
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(dict(type_counter), f, ensure_ascii=False, indent=2)
    
    print(f"处理完成！处理了 {len(data)} 条数据")
    print(f"共找到 {len(type_counter)} 种不同的案件类型")
    print(f"处理后的数据已保存到: {output_file}")
    print(f"统计结果已保存到: {stats_file}")

# 使用示例
if __name__ == "__main__":
    input_filename = "datatager_legal_split_cases5.json"  # 输入文件名
    output_filename = "fcaclass_legal_split_cases_5class.json"  # 输出文件名
    
    process_legal_cases(input_filename, output_filename)