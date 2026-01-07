import torch
from PIL.Image import Image

import utils
import config
from dataset import get_labels
from model import GruCtcModel

# 验证码识别
class CaptchaRecognition:
    def __init__(self,num_classes):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = GruCtcModel(out_features=num_classes).to(self.device)
        self.ckpt = torch.load(config.MODELS_DIR / 'last.pth', weights_only=True)
        self.model.load_state_dict(self.ckpt['model'])
        self.model.eval()

        # 图像预处理（与训练时一致）
        self.transform = utils.get_transform()
        # print(self.model)

        ## 加载码表
        self.json_data = get_labels()

    def predict(self, image: Image):

        img_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():

            output = self.model(img_tensor)

            probs = torch.softmax(output, dim=2)
            prob, pred = torch.max(probs, dim=2)

            probs = prob.squeeze(0).tolist()
            preds = pred.squeeze(0).tolist()

            result,sig4,mean = utils.ctc_str_index(data=preds,label_map=self.json_data,probs=probs)

        return {
            "code": result,
            "char_prob":sig4,
            "confidence": mean
        }