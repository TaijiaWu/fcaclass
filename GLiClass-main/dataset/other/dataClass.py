
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any
# example = {
#     "text": "A new machine learning platform automates complex data workflows but faces integration issues.",
#     "all_labels": ["AI", "automation", "data_analysis", "usability", "integration"],
#     "true_labels": ["AI", "integration", "automation"]
# }

class ClassPoolGenerator:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
    
    def load_json_file(self, file_path: str) -> Dict[str, Any]:
        """加载JSON文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"文件 {file_path} 未找到")
            return {}
        except json.JSONDecodeError:
            print(f"文件 {file_path} JSON格式错误")
            return {}
    
    def calculate_cosine_similarity(self, class_texts: List[str], allclass_texts: List[str]) -> np.ndarray:
        """计算余弦相似度"""
        # 合并所有文本进行向量化
        all_texts = class_texts + allclass_texts
        tfidf_matrix = self.vectorizer.fit_transform(all_texts)
        
        # 计算相似度矩阵
        similarity_matrix = cosine_similarity(tfidf_matrix)
        
        # 提取class与allclass之间的相似度
        class_count = len(class_texts)
        class_similarities = similarity_matrix[:class_count, class_count:]
        
        return class_similarities
    
    def select_confusion_classes(self, class_texts: List[str], allclass_texts: List[str], 
                               num_confusion: int = 4) -> List[str]:

        # 排除已经在class中的文本
        available_classes = [cls for cls in allclass_texts if cls not in class_texts]
        if len(available_classes) <= num_confusion:
            return available_classes

        """选择混淆类别"""
        # 计算相似度
        similarity_matrix = self.calculate_cosine_similarity(class_texts, available_classes)
   
        
        # 计算每个allclass与所有class的平均相似度
        avg_similarities = np.mean(similarity_matrix, axis=0)
        
        # 获取相似度排序的索引
        sorted_indices = np.argsort(avg_similarities)
        
        # 选择中间范围的类别（排除最高和最低的）
        # total_available = len(available_classes)
        # exclude_count = max(0, (total_available - num_confusion) // 2)
        
        
        # 选择中间范围的索引
        # selected_indices = sorted_indices[len(sorted_indices)-num_confusion:len(sorted_indices)-1]

        # 相似度最低
        selected_indices = sorted_indices[len(sorted_indices)-num_confusion:len(sorted_indices)]

        # # 相似度最高
        # selected_indices = sorted_indices[：num_confusion-1]
        # print(selected_indices)
        
        # 获取选中的类别
        selected_classes = [available_classes[i] for i in selected_indices]
        
        return selected_classes
    
    def generate_class_pool(self, class_file_path: str, allclass_file_path: str, 
                          output_file_path: str = None):
        """生成class pool"""
            # 加载文件
            # 读取JSON文件
        with open(class_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        allclass_data = self.load_json_file(allclass_file_path)
        all_classes = allclass_data.get("allclass", [])
        # 处理每条数据
        for item in data:
            # 提取目标类别和候选类别
            target_classes = item.get('true_labels', [])
            # 选择混淆类别
            confusion_classes = self.select_confusion_classes(target_classes, all_classes,10-len(target_classes))

            # 构建class pool（包含目标类别和混淆类别）
            class_pool = target_classes + confusion_classes
            item["all_labels"] = class_pool

             # 创建结果字典

            result = {
                "classpool": class_pool,
                "class": target_classes,
                "confusion_classes": confusion_classes
            }

            
        # 保存处理后的数据
        with open(class_file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        
        # if not class_data or not allclass_data:
        #     return {}
        
        # # 提取class和allclass
        # target_classes = class_data.get("class", [])
        # all_classes = allclass_data.get("allclass", [])
        
        # if not target_classes or not all_classes:
        #     print("未找到有效的class或allclass数据")
        #     return {}
        
        # # 选择混淆类别
        # confusion_classes = self.select_confusion_classes(target_classes, all_classes)
        
        # # 构建class pool（包含目标类别和混淆类别）
        # class_pool = target_classes + confusion_classes
        
       
        
        return result
    
    # def process_multiple_files(self, class_files: List[str], allclass_file_path: str, 
    #                          output_dir: str = None):
    #     """处理多个class文件"""
    #     results = {}
        
    #     for class_file in class_files:
    #         print(f"处理文件: {class_file}")
    #         result = self.generate_class_pool(class_file, allclass_file_path)
            
    #         if result:
    #             # 生成输出文件名
    #             if output_dir:
    #                 import os
    #                 base_name = os.path.splitext(os.path.basename(class_file))[0]
    #                 output_file = os.path.join(output_dir, f"{base_name}_with_pool.json")
    #                 self.generate_class_pool(class_file, allclass_file_path, output_file)
                
    #             results[class_file] = result
        
    #     return results

# 使用示例
def main():
    # 初始化生成器
    generator = ClassPoolGenerator()
    
    # 文件路径（请根据实际情况修改）
    class_file_path = "fcaclass_legal_split_cases_5class.json"  # 包含"class"字段的JSON文件
    allclass_file_path = "allclass.json"  # 包含"allclass"字段的JSON文件
    output_file_path = "result_with_pool.json"
    
    # 生成class pool
    result=generator.generate_class_pool(
        class_file_path, 
        allclass_file_path, 
        output_file_path
    )
    
    # # 打印结果
    # print("目标类别:", result.get("class", []))
    # print("混淆类别:", result.get("confusion_classes", []))
    # print("Class Pool:", result.get("classpool", []))
    
    # 如果需要处理多个class文件
    # class_files = ["class1.json", "class2.json", "class3.json"]
    # generator.process_multiple_files(class_files, allclass_file_path, "output_directory")

if __name__ == "__main__":
    main()

#       {
#     "allclass": ["侵权行为","人身损害赔偿","行政责任","民事诉讼"，"医疗事故和医疗纠纷"，"法定继承权和财产分割"，"人身损害赔偿"，"行政责任": ，"民事诉讼"，"交通事故责任"，"违法行为赔偿"，"借款合同"]
#     "classpool": ["侵权行为","人身损害赔偿","行政责任","民事诉讼"，"医疗事故和医疗纠纷"，"法定继承权和财产分割"]
#     "class": ["侵权行为","人身损害赔偿"]
#   }