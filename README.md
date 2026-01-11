## 图片验证码识别

---
### 项目简介

本项目提供一个轻量级图片验证码（CAPTCHA）识别模型，并配有本地HTTP服务，
支持多种常见验证码样式（如数字、字母、干扰线、噪点等）。
模型基于深度学习技术框架，作为深度学习参考与学习案例。

### 特点
1、支持4-6位数字字母验证码。  
2、自适应多种干扰（噪点、划线、扭曲、背景纹理）。  
3、本地服务快速验证，返回 JSON 格式识别结果。  
4、基于pytorch开发，模型为 Resnet18+Gru+CtcLoss。  
5、断点保存模型，继续训练，合并分段loss,acc。
6、批量识别验证码。



### 环境与主要依赖

```bash
pip install -r requirements.txt

fastapi==0.115.13
uvicorn==0.40.0

pandas==2.2.3
pillow==11.1.0
tensorboard==2.19.0
torch==2.5.1+cu124
torchaudio==2.5.1
torchvision==0.20.1
tqdm==4.67.1
```

### 项目结构
```bash
captcha_service/
├─ README.md
├─ requirements.txt
├─data
│  ├─processed   处理后数据 .jsonl 格式
│  └─raw
│      ├─train   训练集
│      └─valid   验证集
│      └─test    测试集
├─logs
│  ├─accuracies  分段准确率文件
│  ├─loss        分段loss文件
│  └─merged      合并后文件
├─model          模型
│
└─src
   └─ api_server.py   fastapi 服务
   └─ config.py       配置文件
   └─ dataset.py      dataloader
   └─ predict.py      加载模型预测数据
   └─ process.py      数据预处理
   └─ test.py         测试数据集
   └─ train_evaluate.py   训练并验证数据集
   └─ utils.py        工具类
   └─ baseLabel.json  码表
   └─ gen_folder.py   生成项目目录
   └─ genCaptcha.py   生成图片验证码
```

### 使用步骤

#### 创建目录

```bash
运行  gen_folder.py
```

#### 生成验证码(不定长4-6位)
```bash
运行 genCaptcha.py
```
![4V32](./imgs/4V32_80325e10dcdbbec93b3c6856cb0b4392.jpg)
![9UVK21](./imgs/9UVK21_84474b1aa7b328fcefe00a7b1c309ad3.jpg)
![9UVK21](./imgs/GRBPR_98282b2d1cc99c8eeaf575b95437c290.jpg)

在 raw 文件夹下生成 训练集，验证集和测试集

#### 预处理
```bash
运行 process.py 
```
在 processed 文件夹下生成不同数据集的.jsonl文件，记录验证码,标签和长度
```bash
{"input":"4V32","target":[4,8,3,2],"length":4}
```

#### dataloader 创建

由于是不定长验证码，输入是图片张量，而标签则是每个验证码值，由于长度不一需要每batch
填充padding凑齐
```bash
def padSequence(batch):
    """
        只填充标签，其他不变
    """
    img_tensors, target_tensors,lengths = zip(*batch)
    target_tensors = pad_sequence(target_tensors,
                                  batch_first=True,
                                  padding_value=config.PADDING)
    input_tensors = torch.stack(img_tensors,dim=0)
    return input_tensors,target_tensors,lengths
```
保证每次遍历dataloader时，是图片张量，填充后的标签与真实的验证码长度

#### 训练
基于 Resnet18+Gru+CtcLoss 模型，这里只使用Resnet18的特征提取层，将提取数据
转入双向GRU模型，将图片的宽度作为时间步送入模型中，再根据CTC，计算出每个时间步的
概率最大的字符.  
```bash
运行 train_evaluate.py 
```
模型开始训练，边训练边验证，，这边是从第4轮开始验证，每隔2轮训练
验证一次(可自定义开始验证的轮数)，也可以随时终止训练，断点续训。生成的
loss和acc也将保存到logs中，程序自动停止或人为终止会将合并数据，打开
tensorboard可观察断点后合并的曲线。训练集1.4万张左右，验证集，测试集正确率均可达85%以上，
2万张可以达到92%以上。
```bash
cd logs/merged 

运行  tensorboard --logdir=./
```
![acc_epoch](./imgs/acc_epoch.png)  

![loss_epoch](./imgs/loss_epoch.png)


运行 测试集，可以将无法识别的字符收集起来，存入.csv文件，方便后续补充样本类型
```bash
运行 test.py 
```

#### 本地服务

加载模型，post请求 http://127.0.0.1:8001/predict
批量识别验证码
```bash

try:
    classifier = CaptchaRecognition(num_classes=len(dataset.get_labels()))
    print(f"模型加载成功")
except Exception as e:
    print(f"⚠️ 模型加载失败: {e}")
    classifier = None

    
@app.post("/predict",response_model=PredictionResponse)
async def predict(file:UploadFile):

    response = {}
    results = []
    for f in file:
        contents = await f.read()
        print(f.size, f.content_type, f.filename)
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        result = classifier.predict(image)
        results.append(result)
    response['data'] = results
    response['code'] = 200

    return response

 
```

返回格式：验证码，每个字符概率，平均概率
```bash
{
	"data": [
		{
			"captcha_code": "4V32",
			"char_prob": [
				0.9987,
				1,
				0.9999,
				0.9983
			],
			"confidence": "0.999225"
		},
		{
			"captcha_code": "9UVK21",
			"char_prob": [
				0.9942,
				0.9985,
				0.9973,
				0.9989,
				0.9999,
				0.9981
			],
			"confidence": "0.997817"
		}
	],
	"code": 200
}
```

注意：该模型只是在本验证码集中有效，不解决Domain Overfitting。

#### 📧 联系方式
如有问题，请提交 GitHub Issue，欢迎指正