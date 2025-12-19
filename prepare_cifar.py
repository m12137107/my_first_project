import os
import torch
import torchvision
from torchvision import transforms
from pathlib import Path
from tqdm import tqdm
from PIL import Image

def prepare_cifar_for_llamagen(root_dir="./data/cifar10_formatted"):
    print(f"准备将 CIFAR-10 数据处理并保存到: {root_dir}")
    
    # 定义转换：
    # 1. 调整大小到 256x256 (为了适配论文的 VQGAN 下采样率 f=16)
    # 2. 这里的转换仅用于临时处理，我们最后保存为 PNG
    transform = transforms.Compose([
        transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC),
    ])

    # 下载 CIFAR-10 数据集
    print("正在下载 CIFAR-10 (如果已存在将自动跳过)...")
    # data_raw 仅用于存放原始的 cifar 文件，不参与训练

    train_set = torchvision.datasets.CIFAR10(root='./data_raw', train=True, download=False)
    val_set = torchvision.datasets.CIFAR10(root='./data_raw', train=False, download=False)
    def save_dataset(dataset, split_name):
        output_dir = Path(root_dir) / split_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"开始处理 {split_name} 集...")
        # CIFAR-10 的标签是 0-9
        for i in range(len(dataset)):
            img, label = dataset[i] # 这里获取的是原始 PIL Image 和 label
            
            # 转换图片大小
            img_resized = transform(img)

            # 创建类别文件夹 (ImageNet 格式要求: root/class_id/xxx.png)
            class_dir = output_dir / str(label)
            class_dir.mkdir(exist_ok=True)
             
            # 保存图片
            file_name = f"{i}.png"
            img_resized.save(class_dir / file_name)
            
            if i % 5000 == 0:
                print(f"[{split_name}] 已处理 {i}/{len(dataset)} 张图片...")

    save_dataset(train_set, "train")
    save_dataset(val_set, "val")
    print(f"数据准备完成！保存在 {root_dir}")

if __name__ == "__main__":
    prepare_cifar_for_llamagen()