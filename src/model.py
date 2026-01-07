import torch
import torch.nn as nn
from torchvision.models import resnet18
import config


class GruCtcModel(nn.Module):
    """
        模型搭建：
            ResNet18 + GRU + CTC
    """
    def __init__(self,out_features):
        super(GruCtcModel, self).__init__()

        # 主干特征提取
        self.bone = nn.Sequential(*list(resnet18().children())[:-3])

        self.drop = nn.Dropout2d(0.2)

        height, width = config.IMAGE_SHAPE

        t = torch.randn(1, 3, height, width)

        batch,dim,height,width = self.bone(t).shape

        input_size = dim * height

        # input_size 作为单步的维度
        self.gru=nn.GRU(input_size=input_size,
                        hidden_size=config.HIDDEN_SIZE,
                        batch_first=True,
                        bidirectional=True)

        self.linear = nn.Linear(in_features=config.HIDDEN_SIZE * 2,
                                out_features=out_features)

    def forward(self, x):

        x = self.bone(x)

        bone = self.drop(x)

        batch, dim, height, width = bone.shape

        gru_shape = bone.reshape(batch, width, dim * height)

        outputs,hidden = self.gru(gru_shape) # outputs  torch.Size([1, 10, 256])

        batch,seq_len,hidden_dim = outputs.shape

        linear_shape = outputs.reshape(batch*seq_len, hidden_dim)

        linear_result = self.linear(linear_shape)

        result = linear_result.reshape(batch, seq_len, -1)

        return result







