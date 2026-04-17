这是一个 EfficientNetV2-S 二分类模型。
训练时未使用 timm，使用的是脚本内置的本地 EfficientNetV2-S 结构。
权重文件：best_model.pth
模型脚本：efficientnetv2_binary_train_compat.py
目标图片：p3.PNG

标签含义：
0 = 未出血
1 = 出血

请基于该模型对 p3.PNG 生成 Grad-CAM 叠加图。