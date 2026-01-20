import torch
import torch.nn as nn

# 定义AlexNet模型
class AlexNet(nn.Module):
    def __init__(self, num_classes=1000):
        super(AlexNet, self).__init__()
        # 第一层卷积：卷积核大小11x11，输入通道3，输出通道96，步幅4，填充值2
        self.features = nn.Sequential(
            # 输入：[N, 3, 224, 224]
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2),
            # 输出：[N, 96, 55, 55]
            # FIXME: 省略了局部响应归一化（LRN），可以用BatchNorm替代，加在卷积操作之后
            nn.ReLU(inplace=True),
            # 最大池化层：窗口大小3x3，步幅2
            nn.MaxPool2d(kernel_size=3, stride=2),
            # 输出：[N, 96, 27, 27]

            # 第二层卷积：卷积核大小5x5，输入通道96，输出通道256，填充值2
            nn.Conv2d(96, 256, kernel_size=5, padding=2),
            # 输出：[N, 256, 27, 27]
            nn.ReLU(inplace=True),
            # LRN（可省略）
            nn.MaxPool2d(kernel_size=3, stride=2),
            # 输出：[N, 256, 13, 13]

            # 第三层卷积：卷积核大小3x3，输入通道256，输出通道384，填充值1
            nn.Conv2d(256, 384, kernel_size=3, padding=1),
            # 输出：[N, 384, 13, 13]
            nn.ReLU(inplace=True),

            # 第四层卷积：卷积核大小3x3，输入通道384，输出通道384，填充值1
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            # 输出：[N, 384, 13, 13]
            nn.ReLU(inplace=True),

            # 第五层卷积：卷积核大小3x3，输入通道384，输出通道256，填充值1
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            # 输出：[N, 256, 13, 13]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            # 输出：[N, 256, 6, 6]
        )

        # 全连接层部分
        self.classifier = nn.Sequential(
            # 第六层全连接层：输入节点256*6*6，输出节点4096
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            # 第七层全连接层：输入节点4096，输出节点4096
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            # 输出层：输入节点4096，输出节点为类别数
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        # 前向传播函数
        x = self.features(x)
        # 展平张量，从[N, 256, 6, 6]变为[N, 256*6*6]
        x = x.view(x.size(0), 256 * 6 * 6)
        x = self.classifier(x)
        return x

model = AlexNet(num_classes=1000)
model.eval()
input = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model,
    input,
    "alexnet.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"},
    },
    opset_version=12,
)