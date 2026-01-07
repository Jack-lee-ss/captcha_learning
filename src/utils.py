import itertools
import os
import shutil
from operator import itemgetter

import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter
import config
from torchvision.transforms import transforms


def ctc_str_index(data,label_map,probs):
    path_val, path_pos = [], []
    start = 0
    for v, gp in itertools.groupby(data):
        if v !=0:
            path_val.append(v)
            path_pos.append(start)
        start += len(list(gp))
    temp = []
    for i in path_val:
        for key, value in label_map.items():
            if i == value:
                temp.append(key)
    result = "".join(temp)
    sig4 = [float(f"{x:.4g}") for x in itemgetter(*path_pos)(probs)]
    mean = f"{sum(sig4) / len(sig4):4g}"
    return result,sig4,mean

def ctc_to_str(data, label_map):

    path = [k for k, _ in itertools.groupby(list(data))]

    result = [id for id in path if id != 0]

    return tensor2str(t=result, json_data=label_map,flag=False)


def tensor2str(t,json_data,flag=True):

    listT = t.tolist() if flag==True else t

    temp = []
    for i in listT:
        for key, value in json_data.items():
            if i == value:
                temp.append(key)
    result = "".join(temp)
    return result


def mergeTb(path,mergePath,tag):
    """
    :param path:  断点日志路径
    :param mergePath: 合并后日志路径
    :param tag: 标签
    :return:
    """
    old_dirs = path
    folders = [str(old_dirs / p) for p in os.listdir(old_dirs)]

    new_dir = mergePath

    tag_new = tag_old = tag

    shutil.rmtree(new_dir, ignore_errors=True)
    writer = SummaryWriter(new_dir)

    df_all = []
    for d in folders:
        ea = EventAccumulator(d).Reload()
        if tag_old not in ea.Tags()['scalars']:  # 不存在就跳过
            continue
        df = pd.DataFrame(ea.Scalars(tag_old), columns=['wall_time', 'step', 'value'])
        df_all.append(df)

    df_all = pd.concat(df_all).sort_values('step')  # 按 step 重排
    for row in df_all.itertuples(index=False):
        writer.add_scalar(tag_new, row.value, row.step)
    writer.close()

    print(f'合并完成 → tensorboard --logdir {new_dir}')


def get_transform():
    # 变换图片
    return transforms.Compose([
        transforms.Resize(config.IMAGE_SHAPE),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.RandomAffine(degrees=5, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        # transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize((0.79490087, 0.79427771, 0.79475806),
                             (0.30808181, 0.30900241, 0.30821851))
    ])
