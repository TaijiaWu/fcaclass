from gliclass import GLiClassModel, ZeroShotClassificationPipeline
from transformers import AutoTokenizer

# 加载训练好的模型
model = GLiClassModel.from_pretrained("knowledgator/gliclass-edge-v3.0")
tokenizer = AutoTokenizer.from_pretrained("knowledgator/gliclass-edge-v3.0")

pipeline = ZeroShotClassificationPipeline(
    model, tokenizer, classification_type='multi-label', device='cuda:0'
)
# gliclass-large-v3.0
# 进行预测
# text = "男方有酗酒家暴现象，无实质性证据，屡次上丈母娘家里闹腾，现有房屋一套，如果女方承担孩子抚养权又会如何分配？"
# labels = ["家庭暴力", "财产分割和财务协议", "子女抚养权和监护权", "交通事故责任", "侵权行为", "借款纠纷"]
text = "One day I will see the world!"
labels = ["travel", "dreams", "sport", "science", "politics"]
results = pipeline(text, labels, threshold=0.5)[0]
# results = pipeline(text, labels, threshold=0.7)[0]

for result in results:
    print(f"{result['label']} => {result['score']:.3f}")

# ```python
# from gliclass import GLiClassModel, ZeroShotClassificationPipeline
# from transformers import AutoTokenizer

# model = GLiClassModel.from_pretrained("knowledgator/gliclass-small-v1.0")
# tokenizer = AutoTokenizer.from_pretrained("knowledgator/gliclass-small-v1.0")

# pipeline = ZeroShotClassificationPipeline(
#     model, tokenizer, classification_type='multi-label', device='cuda:0'
# )

# text = "One day I will see the world!"
# labels = ["travel", "dreams", "sport", "science", "politics"]
# results = pipeline(text, labels, threshold=0.5)[0]

# for result in results:
#     print(f"{result['label']} => {result['score']:.3f}")
# ```
#  "instruction": "你是一位经验丰富的律师，请帮我把逻辑复杂的案子分解成若干个子案件，要求案件彼此独立，不要做多余的解释，起码要有3个不同类型的子案件",
#         "input": "男方有酗酒家暴现象，无实质性证据，屡次上丈母娘家里闹腾，现有房屋一套，如果女方承担孩子抚养权又会如何分配？",
#         "output": "1、家庭暴力：男方存在酗酒和家暴行为，尽管没有实质性证据，但这可能成为离婚案件中的一个重要问题。\n2、财产分割和财务协议：除了房屋之外，还需要考虑分割其他财产和资产，并制定财务协议。\n3、子女抚养权和监护权：如果女方承担孩子的抚养权，需要考虑如何分配其他财产以支持孩子的成长和发展。"
    