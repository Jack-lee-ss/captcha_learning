import hashlib
import random
import time

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# 尝试加载系统字体（更清晰），失败则用默认字体
try:
    # 可替换为你本地的字体路径，如 "msyh.ttc"（微软雅黑）等
    font = ImageFont.truetype("arial.ttf", 15)
except:
    font = ImageFont.load_default()


def generate_captcha_text(length_min=4, length_max=8, char_set=None):
    if char_set is None:
        char_set = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    length = random.randint(length_min, length_max)
    return ''.join(random.choices(char_set, k=length))


def create_captcha_image(text, width=200, height=80, line_count=8, line_width=2, noise_dots=150):
    """
    生成强干扰验证码图片
    :param text: 验证码文本
    :param width: 图片宽度
    :param height: 图片高度
    :param line_count: 干扰线条数（越多越乱）
    :param line_width: 干扰线宽度（1~3 较明显）
    :param noise_dots: 噪点数量
    """
    # 创建白色背景图像
    image = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    # 绘制验证码文本（居中 + 随机颜色/轻微抖动）
    text_bbox = draw.textbbox((0, 0), text, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    x = max(10, (width - text_w) // 2 + random.randint(-5, 5))
    y = max(10, (height - text_h) // 2 + random.randint(-5, 5))
    text_color = (random.randint(0, 100), random.randint(0, 100), random.randint(0, 100))
    draw.text((x, y), text, fill=text_color, font=font)

    #  添加明显的干扰线（更多、更粗、颜色更深）
    for _ in range(line_count):
        # 随机起点和终点（可超出图片边界，制造贯穿效果）
        x1 = random.randint(-20, width + 20)
        y1 = random.randint(-20, height + 20)
        x2 = random.randint(-20, width + 20)
        y2 = random.randint(-20, height + 20)
        line_color = (random.randint(0, 180), random.randint(0, 180), random.randint(0, 180))
        draw.line((x1, y1, x2, y2), fill=line_color, width=line_width)

    #  添加更多噪点
    for _ in range(noise_dots):
        x = random.randint(0, width - 1)
        y = random.randint(0, height - 1)
        dot_color = (random.randint(0, 200), random.randint(0, 200), random.randint(0, 200))
        draw.point((x, y), fill=dot_color)

    return image


def run(train):
    code = generate_captcha_text(4, 6)
    img = create_captcha_image(
        code,
        width=80,
        height=40,
        line_count=5,       # 增加到 12 条线
        line_width=2,       # 线宽 3 像素（明显变粗）
        noise_dots=150      # 更多噪点
    )

    text = code + str(time.time())
    md5_value = hashlib.md5(text.encode('utf-8')).hexdigest()

    suffix = code+"_"+md5_value

    if train is not None:
        path = "../data/raw/train/"+suffix+".jpg" if train else "../data/raw/valid/"+suffix+".jpg"
    else:
        path = "../data/raw/test/"+suffix+".jpg"

    img.save(path)


if __name__ == '__main__':

    for i in tqdm(range(230)):
        run(train=True)
        # run(train=False)
        # run(train=None)