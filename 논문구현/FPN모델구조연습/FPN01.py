import torch
from torch.nn import Module, Sequential, LazyConv2d, Upsample, MaxPool2d, BatchNorm2d, ReLU, MultiheadAttention
from torchvision.models import resnet50

""" 
FPN 용도
서로 다른 크기의 객체를 효과적으로 탐지하기 위해 사용함.

FPN는 완전 새롭게 설계된 모델이 아니라 기존 convolutional network에서 지정한 layer별로 feature map을 추출하여 수정하는 네트워크라고 이해하면 된다.

기존 CNN은 깊이 들어가면 질감을 파악하기에는 좋은데, 해상도가 낮아서 픽셀 몇개로 이루어진 작은 객체는 무엇인지(의미)를 모름.
즉, 고수준의 의미정보를 깊은 곳에서 추출하고, 부족한 해상도(위치정보)는 얕은 계층에서 가져오면 장점들만 가져온다. 이 아이디어임.

깊은 특징맵은 확대해서(해상도를 올려서) 얕은 특징맵에 더해주는 것이다. 그러면 의미 정보와 위치 정보를 둘 다 잡을 수 있다.
"""

# [FPN사진/구현1.png]
class FPNConfiguration(Module):
    def __init__(self):
        super(FPNConfiguration, self).__init__() 
        
        # 논문에는 ResNet-50으로 노란색 
        resnet = resnet50()
        
        # Conv1
        self.stem = Sequential(
            resnet.conv1, 
            resnet.bn1,
            resnet.relu 
        )
        
        # MaxPool2D
        # ResNet-50에서는 MaxPooling을 딱 처음에 한 번만 사용한다.  
        self.maxpool = resnet.maxpool
        
        # Bottom-up Pathway
        self.encoder = Sequential(
            resnet.layer1, # c2 resnet50의 layer에는 Maxpooling이 없다. 대신 layer2, 3, 4의 첫 번째 잔차 블록 내부에서 stride=2인 Convolution을 사용하여 피처맵 크기를 줄인다. 
            resnet.layer2, # c3
            resnet.layer3, # c4
            resnet.layer4  # c5
        )
        
        # Lateral이다. 1x1 선을 표현한 것이다. 
        # LazyConv2d 라도 처음에 입력받은 in_Channel로 고정하기 때문에, 여러개 해서 계속 바꿔야 한다.
        self.lateral5 = LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same") # 어차피 1x1Conv라서 padding 을 valid로 하든 same으로 하든 같음. 
        self.lateral4 = LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same")
        self.lateral3 = LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same")
        self.lateral2 = LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same")
        
        # Upsampling
        self.upsample = Upsample(scale_factor=2, mode="nearest")
        
        # 3x3 Conv By Anti-Aliasing 
        self.anti_aliasingM5 = LazyConv2d(out_channels=256, kernel_size=3, stride=1, padding="same")
        self.anti_aliasingM4 = LazyConv2d(out_channels=256, kernel_size=3, stride=1, padding="same")
        self.anti_aliasingM3 = LazyConv2d(out_channels=256, kernel_size=3, stride=1, padding="same")
        self.anti_aliasingM2 = LazyConv2d(out_channels=256, kernel_size=3, stride=1, padding="same")
        
        # 3x3 Conv By 객체 후보 영역을 예측하기 위한 특징 추출
        self.RPN_Conv2d = Sequential(
            LazyConv2d(out_channels=256, kernel_size=3, stride=1, padding="same"),
            ReLU()
        )
        
        # Objectness
        # out_channels 6인 이유: Anchor는 3개이다. 각각 세로로 긴 박스, 정사각형 박스, 가로로 긴 박스이다. 
        # 이제 각각의 Anchor에 대해 객체인지, 배경인지 판단해야 한다.
        """ 
        | Anchor   | 객체 점수 | 배경 점수 |
        | Anchor 1 |      1    |    4     |
        | Anchor 2 |      3    |    1     |
        | Anchor 3 |      1    |    3     |
        
        --> 이렇게 6개 나오니까 out_channels의 개수는 6이다. 
        """
        self.Objectness = LazyConv2d(out_channels=6, kernel_size=1, stride=1, padding="same")
        
        # Boundary box
        # 각 3개의 박스가 쳐지는데, 거기서 중심 X/Y 좌표 이동량, 너비/높이 변화량을 알아야 하니까 총 12개.
        self.boundary_box = LazyConv2d(out_channels=12, kernel_size=1, stride=1, padding="same")
        
    def forward(self, x):
        x = self.stem(x)
        x = self.maxpool(x)
        
        c2 = self.encoder[0](x)
        c3 = self.encoder[1](c2)
        c4 = self.encoder[2](c3)
        c5 = self.encoder[3](c4)
        
        M5 = self.lateral5(c5)
        
        # Lateral Connection 부분
        M4 = self.upsample(M5) + self.lateral4(c4)
        M3 = self.upsample(M4) + self.lateral3(c3)
        M2 = self.upsample(M3) + self.lateral2(c2)
        
        
        # Anti-Aliasing 을 위한 Conv 3x3 화살표 부분
        P5 = self.anti_aliasingM5(M5)
        P4 = self.anti_aliasingM4(M4)
        P3 = self.anti_aliasingM3(M3)
        P2 = self.anti_aliasingM2(M2)
        
        # 객체 후보 영역을 예측하기 위한 특징 추출을 위한 3x3Conv 박스로 가는 화살표 부분
        RPN_P5 = self.RPN_Conv2d(P5)
        RPN_P4 = self.RPN_Conv2d(P4)
        RPN_P3 = self.RPN_Conv2d(P3)
        RPN_P2 = self.RPN_Conv2d(P2)
        
        Objectness_P5 = self.Objectness(RPN_P5)
        Objectness_P4 = self.Objectness(RPN_P4)
        Objectness_P3 = self.Objectness(RPN_P3)
        Objectness_P2 = self.Objectness(RPN_P2)
        
        Boundary_Box_P5 = self.boundary_box(RPN_P5)
        Boundary_Box_P4 = self.boundary_box(RPN_P4)
        Boundary_Box_P3 = self.boundary_box(RPN_P3)
        Boundary_Box_P2 = self.boundary_box(RPN_P2)
        
        Objectness_score = [Objectness_P5, Objectness_P4, Objectness_P3, Objectness_P2]
        Boundary_Box_score = [Boundary_Box_P5, Boundary_Box_P4, Boundary_Box_P3, Boundary_Box_P2]  
        
        return Objectness_score, Boundary_Box_score