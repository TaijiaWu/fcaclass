
## Datasete
数据集为[Title](GLiClass-main/dataset/fcaclass_legal_split_cases.json)，已处理。

## Model
模型位置：GLiClass-main\GLiClass-main


## change
在输入模型前，将label tokenize后的序列用fft转换成频域上的序列
from scipy.fftpack import fft
tokenized_inputs['labels']=fft(tokenized_inputs['labels'])

## notes
uniencoder
encoder_decoder
biencoder
三种编码方式只需要uniencoder，其他两种不用训练。

单标签和多标签，只要多标签。


## job

多标签的unicoder的训练好的模型

若干条label tokenize后的原序列以及fft后的序列，我需要对比。

改之前和改之后的模型效果对比


