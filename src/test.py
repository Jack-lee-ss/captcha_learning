import pandas as pd
import torch
from tqdm import tqdm
import config
from dataset import get_dataloader, get_labels
from model import GruCtcModel
import utils


def evaluate():
    ## 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ## 数据集
    dataloader = get_dataloader(train=None)

    ## 模型
    model = GruCtcModel(len(get_labels())).to(device)
    correct = 0
    total = 0
    ckpt = torch.load(config.MODELS_DIR / 'last.pth', weights_only=True)
    model.load_state_dict(ckpt['model'])

    ### 错误字典
    errorDict={}
    rawList=[]
    predictList = []
    labelList =[]

    ## 加载码表
    json_data = get_labels()

    model.eval()

    for img, label, seq in tqdm(dataloader, desc="evaluate"):
        img, label = img.to(device), label.to(device)

        output = model(img)

        batch,seq_len,dim = output.shape

        for i in range(batch):

            predict = output[i,:,:]

            predict = predict.argmax(1)

            predraw = utils.tensor2str(predict, json_data)

            pred= utils.ctc_to_str(predict, json_data)

            lab = utils.tensor2str(label[i], json_data).replace('_', '')

            total += 1
            if pred == lab:
                correct+=1
            else:
                rawList.append(predraw)
                predictList.append(pred)
                labelList.append(lab)
        # break

    # 可选，查看哪些验证码没有识别出来

    # errorDict['raw'] = rawList
    # errorDict['predict'] = predictList
    # errorDict['label'] = labelList
    # pd.DataFrame(errorDict).to_csv("./error.csv",index=False)
    print(correct/total)

evaluate()