import json
import os
import pandas as pd
import config

"""
 数据预处理：
"""
def process(train):

    ## 读取文件夹下所有文件名
    if train is not None:
        name = 'train.jsonl' if train else 'valid.jsonl'
        path = config.folder_path_train if train else config.folder_path_valid
    else:
        name = 'test.jsonl'
        path = config.folder_path_test

    file_names = os.listdir(path)

    ## 构建码表
    label_map={}

    letters = set()

    file_name = [file_name.split("_")[0] for file_name in file_names]

    for letter in file_name:

        letters.update(letter)

    sorted_letters = ["_"] + sorted(letters)

    for index,key in enumerate(sorted_letters):

        label_map[key] = index

    ### 构建标签文本
    _dataset=[]
    for letters in file_name:
        temp=[]
        length = len(letters)
        for letter in letters:
            index = label_map.get(letter,None)
            temp.append(index)
        _dataset.append({"input": letters,
                          "target": temp,
                          "length":length})

    if not os.path.isfile('baseLabel.json'):
        with open("baseLabel.json", 'w', encoding='utf-8') as json_file:
            json.dump(label_map, json_file, ensure_ascii=False, indent=4)

    pd.DataFrame(_dataset).to_json(config.PROCESSED_DATA_DIR / name, orient='records', lines=True)

process(train=True)  # 训练集
# process(train=False) # 验证集
# process(train=None)  # 测试集

