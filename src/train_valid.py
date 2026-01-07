import os
import time

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from model import GruCtcModel
from utils import tensor2str, ctc_to_str, mergeTb
from dataset import get_dataloader, get_labels
import config


def train_one_epoch(model, train_loader, loss_fn, optimizer,device):

    model.train()
    total_loss = 0.0
    for img, label,seq in tqdm(train_loader, desc="train"):
        img, label = img.to(device), label.to(device).long()
        output = model(img)

        # CTC
        log_probs = torch.log_softmax(output, dim=2)
        log_probs = log_probs.permute(1, 0, 2)
        targets = label.reshape(-1)
        targets = targets[targets != config.PADDING]
        target_lengths = torch.LongTensor(seq)
        input_lengths = torch.IntTensor([log_probs.shape[0]] * log_probs.shape[1])

        loss = loss_fn(log_probs=log_probs, targets=targets,
                       input_lengths=input_lengths,
                       target_lengths=target_lengths)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def valid_one_epoch(model, dataloader, device,json_data):

    correct = 0
    total = 0
    model.eval()
    for img, label, seq in tqdm(dataloader, desc="evaluate"):
        img, label = img.to(device), label.to(device)

        output = model(img)

        batch,seq_len,dim = output.shape

        for i in range(batch):

            predict = output[i,:,:]

            predict = predict.argmax(1)

            pred=ctc_to_str(predict, json_data)

            lab = tensor2str(label[i],json_data).replace('_', '')

            total += 1
            if pred == lab:
                correct += 1

    return correct / total


def train():

    ## 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 训练数据集
    dataloader = get_dataloader(train=True)

    # 验证数据集
    dataloader_evalu = get_dataloader(train=False)

    ## 加载码表
    json_data = get_labels()

    ## 模型
    model = GruCtcModel(len(json_data)).to(device)

    ## 损失函数
    loss_fn = torch.nn.CTCLoss(blank=0).to(device)

    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(),
                                 lr=config.LEARING_RATE,
                                 weight_decay=config.WEIGHT_DECAY)

    # 可视化
    writer_loss = SummaryWriter(config.LOSSES_DIR / time.strftime("%Y-%m-%d-%H-%M-%S"))
    writer_acc = SummaryWriter(config.ACCURACIES_DIR / time.strftime("%Y-%m-%d-%H-%M-%S"))

    # 训练数据
    best_loss = -float('inf')
    patience = 5  # 容忍次数
    no_improve = 0  # 已容忍轮数

    loss_tag = "loss-epoch"
    acc_tag = "acc-epoch"

    try:
        start_epoch = 1
        acc_epoch = 1
        if os.path.exists(config.MODELS_DIR / "last.pth"):
            ckpt = torch.load(config.MODELS_DIR / "last.pth",weights_only=True)  # 读硬盘
            start_epoch = ckpt['epoch'] + 1  # 接着训练下一轮
            model.load_state_dict(ckpt['model'])  # 填回模型
            optimizer.load_state_dict(ckpt['optimizer'])  # 填回优化器
            acc_epoch = ckpt['acc_epoch'] + 1 # 保存模型下一轮
            print(f'接着跑 epoch {start_epoch}')
        else:
            print('从头开始')

        for epoch in range(start_epoch, config.EPOCHS + 1):

            # 训练
            loss = train_one_epoch(model, dataloader, loss_fn, optimizer,device)
            print(f"第{epoch}轮loss: {loss}")

            writer_loss.add_scalar(loss_tag, loss, epoch)

            # 验证
            if (epoch >=4 and epoch % 2 == 0) or (epoch == config.EPOCHS):
                acc = valid_one_epoch(model, dataloader_evalu, device,json_data)
                print("acc: ",acc)

                ## 保存模型
                if acc is not None and acc > best_loss:
                    best_loss = acc
                    torch.save(
                        {'epoch': epoch,
                            'acc_epoch':acc_epoch,
                            'model': model.state_dict(),
                            'optimizer': optimizer.state_dict()}, config.MODELS_DIR / "last.pth")
                    print(f"保存第{epoch}轮模型")

                    writer_acc.add_scalar(acc_tag, acc, acc_epoch)
                    acc_epoch += 1
                    no_improve = 0

                else:
                    no_improve += 1
                    print("no improve", no_improve)

            if no_improve > patience:
                print("stop", no_improve)
                break

    except Exception as e:
        print(e)

    finally:
        writer_loss.close()
        mergeTb(config.LOSSES_DIR,config.MERGE_LOSS_DIR,loss_tag)

        writer_acc.close()
        mergeTb(config.ACCURACIES_DIR,config.MERGE_ACCURACIES_DIR,acc_tag)


train()





