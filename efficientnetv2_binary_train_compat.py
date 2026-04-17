# -*- coding: utf-8 -*-
"""
兼容旧 torchvision 的 EfficientNetV2-S 二分类训练脚本
- 不依赖 torchvision.models.efficientnet_v2_s
- 优先尝试 timm 预训练 EfficientNetV2-S
- 如果 timm 不可用，则回退到内置 EfficientNetV2-S 结构（从零训练）
"""

import os
import time
import random
from collections import OrderedDict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


DATA_DIR = r"endo_bleeding"
RUN_NAME = "bleeding_effnetv2s"
NUM_EPOCHS = 30
BATCH_SIZE = 16
LR = 1e-4
NUM_WORKERS = 2
EARLY_STOP_PATIENCE = 5
IMAGE_SIZE = 224
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = os.path.join("runs", RUN_NAME)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def save_curve(history_df, out_dir):
    plt.figure(figsize=(8, 6))
    plt.plot(history_df["train_loss"], label="train_loss")
    plt.plot(history_df["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.plot(history_df["train_acc"], label="train_acc")
    plt.plot(history_df["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "acc_curve.png"), dpi=200)
    plt.close()

def save_confusion(cm, class_names, out_path):
    plt.figure(figsize=(6, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names)
    plt.yticks(ticks, class_names)
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def build_dataloaders(data_dir):
    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"找不到训练目录：{train_dir}")
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"找不到测试目录：{test_dir}")

    image_transforms = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(size=256, scale=(0.8, 1.0)),
            transforms.CenterCrop(size=IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),
        "test": transforms.Compose([
            transforms.Resize(size=256),
            transforms.CenterCrop(size=IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),
    }

    train_data = datasets.ImageFolder(root=train_dir, transform=image_transforms["train"])
    test_data = datasets.ImageFolder(root=test_dir, transform=image_transforms["test"])

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    class_names = train_data.classes
    if len(class_names) != 2:
        raise ValueError(f"当前目录不是二分类。检测到类别数 = {len(class_names)}，类别名 = {class_names}")

    return train_data, test_data, train_loader, test_loader, class_names


class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class SqueezeExcite(nn.Module):
    def __init__(self, input_channels: int, expand_channels: int, se_ratio: float = 0.25):
        super().__init__()
        squeeze_channels = int(input_channels * se_ratio)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_reduce = nn.Conv2d(expand_channels, squeeze_channels, 1)
        self.act1 = SiLU()
        self.conv_expand = nn.Conv2d(squeeze_channels, expand_channels, 1)
        self.act2 = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        scale = self.avg_pool(x)
        scale = self.conv_reduce(scale)
        scale = self.act1(scale)
        scale = self.conv_expand(scale)
        scale = self.act2(scale)
        return scale * x

class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, groups=1,
                 norm_layer=None, activation_layer=None):
        super().__init__()
        padding = (kernel_size - 1) // 2
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if activation_layer is None:
            activation_layer = SiLU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = norm_layer(out_channels)
        self.act = activation_layer()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class MBConv(nn.Module):
    def __init__(self, kernel_size, in_channels, out_channels, expand_ratio, stride, se_ratio, drop_rate, norm_layer):
        super().__init__()
        self.drop_rate = drop_rate
        self.has_shortcut = (stride == 1 and in_channels == out_channels)
        expanded_channels = in_channels * expand_ratio
        self.expand_conv = ConvBNAct(in_channels, expanded_channels, kernel_size=1,
                                     norm_layer=norm_layer, activation_layer=SiLU)
        self.dwconv = ConvBNAct(expanded_channels, expanded_channels, kernel_size=kernel_size, stride=stride,
                                groups=expanded_channels, norm_layer=norm_layer, activation_layer=SiLU)
        self.SE = SqueezeExcite(in_channels, expanded_channels, se_ratio) if se_ratio > 0 else nn.Identity()
        self.project_conv = ConvBNAct(expanded_channels, out_channels, kernel_size=1,
                                      norm_layer=norm_layer, activation_layer=nn.Identity)
        if self.has_shortcut and drop_rate > 0:
            self.dropout = DropPath(drop_rate)

    def forward(self, x: Tensor) -> Tensor:
        result = self.expand_conv(x)
        result = self.dwconv(result)
        result = self.SE(result)
        result = self.project_conv(result)
        if self.has_shortcut:
            if self.drop_rate > 0:
                result = self.dropout(result)
            result += x
        return result

class FusedMBConv(nn.Module):
    def __init__(self, kernel_size, in_channels, out_channels, expand_ratio, stride, se_ratio, drop_rate, norm_layer):
        super().__init__()
        self.drop_rate = drop_rate
        self.has_shortcut = (stride == 1 and in_channels == out_channels)
        self.has_expansion = (expand_ratio != 1)
        expanded_channels = in_channels * expand_ratio
        if self.has_expansion:
            self.expand_conv = ConvBNAct(in_channels, expanded_channels, kernel_size=kernel_size, stride=stride,
                                         norm_layer=norm_layer, activation_layer=SiLU)
            self.project_conv = ConvBNAct(expanded_channels, out_channels, kernel_size=1,
                                          norm_layer=norm_layer, activation_layer=nn.Identity)
        else:
            self.project_conv = ConvBNAct(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                                          norm_layer=norm_layer, activation_layer=SiLU)
        if self.has_shortcut and drop_rate > 0:
            self.dropout = DropPath(drop_rate)

    def forward(self, x: Tensor) -> Tensor:
        result = self.expand_conv(x) if self.has_expansion else x
        result = self.project_conv(result)
        if self.has_shortcut:
            if self.drop_rate > 0:
                result = self.dropout(result)
            result += x
        return result

class EfficientNetV2(nn.Module):
    def __init__(self, model_cnf, num_classes=1000, num_features=1280, dropout_rate=0.2, drop_connect_rate=0.2):
        super().__init__()
        norm_layer = lambda c: nn.BatchNorm2d(c, eps=1e-3, momentum=0.1)
        stem_filter_num = model_cnf[0][4]
        self.stem = ConvBNAct(3, stem_filter_num, kernel_size=3, stride=2, norm_layer=norm_layer)

        total_blocks = sum([i[0] for i in model_cnf])
        block_id = 0
        blocks = []
        for cnf in model_cnf:
            repeats = cnf[0]
            op = FusedMBConv if cnf[-2] == 0 else MBConv
            for i in range(repeats):
                blocks.append(
                    op(cnf[1],
                       cnf[4] if i == 0 else cnf[5],
                       cnf[5],
                       cnf[3],
                       cnf[2] if i == 0 else 1,
                       cnf[-1],
                       drop_connect_rate * block_id / total_blocks,
                       norm_layer)
                )
                block_id += 1
        self.blocks = nn.Sequential(*blocks)

        head = OrderedDict()
        head["project_conv"] = ConvBNAct(model_cnf[-1][-3], num_features, kernel_size=1, norm_layer=norm_layer)
        head["avgpool"] = nn.AdaptiveAvgPool2d(1)
        head["flatten"] = nn.Flatten()
        if dropout_rate > 0:
            head["dropout"] = nn.Dropout(p=dropout_rate, inplace=True)
        head["classifier"] = nn.Linear(num_features, num_classes)
        self.head = nn.Sequential(head)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x

def efficientnetv2_s_local(num_classes=2):
    model_config = [
        [2, 3, 1, 1, 24, 24, 0, 0],
        [4, 3, 2, 4, 24, 48, 0, 0],
        [4, 3, 2, 4, 48, 64, 0, 0],
        [6, 3, 2, 4, 64, 128, 1, 0.25],
        [9, 3, 1, 6, 128, 160, 1, 0.25],
        [15, 3, 2, 6, 160, 256, 1, 0.25],
    ]
    return EfficientNetV2(model_cnf=model_config, num_classes=num_classes, dropout_rate=0.2)

def build_model(num_classes=2):
    try:
        import timm
        for model_name in ["tf_efficientnetv2_s.in21k_ft_in1k", "efficientnetv2_rw_s", "tf_efficientnetv2_s"]:
            try:
                model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
                print(f"使用 timm 预训练模型: {model_name}")
                return model
            except Exception:
                pass
        print("timm 可用，但预训练 EfficientNetV2-S 创建失败，回退到本地结构。")
    except Exception as e:
        print(f"timm 不可用或导入失败，回退到本地 EfficientNetV2-S。原因: {e}")
    model = efficientnetv2_s_local(num_classes=num_classes)
    print("使用本地 EfficientNetV2-S 结构（无预训练）")
    return model

def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            preds = outputs.argmax(dim=1)
            total_loss += loss.item() * images.size(0)
            total_correct += (preds == labels).sum().item()
            total_samples += images.size(0)
    return total_loss / total_samples, total_correct / total_samples

def train_model(model, train_loader, val_loader, criterion, optimizer, out_dir):
    best_val_loss = float("inf")
    best_epoch = -1
    patience_count = 0
    history = []
    best_model_path = os.path.join(out_dir, "best_model.pth")
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer=None)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "train_acc": train_acc, "val_acc": val_acc})
        print(
            f"Epoch {epoch:03d}/{NUM_EPOCHS} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"time={time.time()-t0:.1f}s",
            flush=True
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_count = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_count += 1
            if patience_count >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch}. Best epoch = {best_epoch}")
                break
    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(out_dir, "history.csv"), index=False, encoding="utf-8-sig")
    save_curve(history_df, out_dir)
    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    return model, history_df

def evaluate_model(model, loader, class_names, out_dir):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())
    cm = confusion_matrix(y_true, y_pred)
    save_confusion(cm, class_names, os.path.join(out_dir, "confusion_matrix.png"))
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    with open(os.path.join(out_dir, "test_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(f"accuracy: {acc:.6f}\n\n")
        f.write("classification_report:\n")
        f.write(report)
    print("\n===== Test Accuracy =====")
    print(f"{acc:.4f}")
    print("===== Classification Report =====")
    print(report)

def main():
    set_seed(SEED)
    ensure_dir(OUTPUT_DIR)
    print(f"DEVICE = {DEVICE}")
    print(f"DATA_DIR = {DATA_DIR}")
    print(f"OUTPUT_DIR = {OUTPUT_DIR}")
    train_data, test_data, train_loader, test_loader, class_names = build_dataloaders(DATA_DIR)
    with open(os.path.join(OUTPUT_DIR, "class_names.txt"), "w", encoding="utf-8") as f:
        for x in class_names:
            f.write(f"{x}\n")
    print(f"Train samples = {len(train_data)}")
    print(f"Test samples  = {len(test_data)}")
    print(f"Class names   = {class_names}")
    model = build_model(num_classes=2).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LR)
    model, history_df = train_model(model, train_loader, test_loader, criterion, optimizer, OUTPUT_DIR)
    evaluate_model(model, test_loader, class_names, OUTPUT_DIR)
    print("\n训练完成，输出文件：")
    for x in ["best_model.pth", "history.csv", "loss_curve.png", "acc_curve.png", "confusion_matrix.png", "test_metrics.txt"]:
        print(os.path.join(OUTPUT_DIR, x))

if __name__ == "__main__":
    main()
