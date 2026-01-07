import os

Folders = ['data/raw/train','data/raw/valid','data/raw/test','data/processed','logs/loss','logs/accuracies','logs/merged']
srcFiles = ['config','dataset','model','process','train_evaluate','utils','api_server']

# 创建目录
for folder in Folders:
    os.makedirs(f"{folder}", exist_ok=True)

# 创建文件
for srcFile in srcFiles:
    open(f"{srcFile}.py", "w").close()