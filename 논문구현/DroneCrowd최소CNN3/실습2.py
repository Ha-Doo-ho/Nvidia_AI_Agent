import torch
from torch.nn import Module, Sequential, LazyConv2d, Upsample, MaxPool2d, BatchNorm2d, ReLU, MultiheadAttention, AvgPool2d
from torch import concat
from torchvision.models import resnet50


""" 
FPN 용도
서로 다른 크기의 객체를 효과적으로 탐지하기 위해 사용함.

FPN는 완전 새롭게 설계된 모델이 아니라 기존 convolutional network에서 지정한 layer별로 feature map을 추출하여 수정하는 네트워크라고 이해하면 된다.

기존 CNN은 깊이 들어가면 질감을 파악하기에는 좋은데, 해상도가 낮아서 픽셀 몇개로 이루어진 작은 객체는 무엇인지(의미)를 모름.
즉, 고수준의 의미정보를 깊은 곳에서 추출하고, 부족한 해상도(위치정보)는 얕은 계층에서 가져오면 장점들만 가져온다. 이 아이디어임.

깊은 특징맵은 확대해서(해상도를 올려서) 얕은 특징맵에 더해주는 것이다. 그러면 의미 정보와 위치 정보를 둘 다 잡을 수 있다.
"""

#논문의 Figure.5 노란색 박스들이다. 
# 모델은 특징추출기(backbone)로 FPN을 사용하며, FPN에서 Pn(회색박스) 까지 사용한다. [모델구현범위사진/FPN.png]  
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
        self.lateral5 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()
        ) # 어차피 1x1Conv라서 padding 을 valid로 하든 same으로 하든 같음. 
        
        self.lateral4 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()
        )
        
        self.lateral3 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()    
        )
        
        self.lateral2 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()    
        )
        
        
        # Upsampling
        self.upsample = Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        
        # 3x3 Conv By Anti-Aliasing 
        # 저자의 ResNet-50 경로는 P5에 3x3 합성곱을 추가하지 않는다. 실제로 논문 봐도 3x3 표시가 없다. 
        self.anti_aliasingM4 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=3, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()    
        )
        
        self.anti_aliasingM3 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=3, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()    
        )
        
        self.anti_aliasingM2 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=3, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()    
        )
        
        # 크기 통일. 기존 평균 풀링은 그대로 둔다. 
        self.avgpool = AvgPool2d(kernel_size=2, stride=2)
        self.upsample4X = Upsample(scale_factor=4, mode="bilinear", align_corners=False) # 4배 확대하는 용도
        
        # 이어붙인(concat) 채널 1024개를 256개로 가공한다.
        self.fusion = Sequential(
            LazyConv2d(out_channels=256, kernel_size=3, padding="same", bias=False),
            BatchNorm2d(num_features=256),
            ReLU(),
            LazyConv2d(out_channels=256, kernel_size=1)
        )
        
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
        P5 = M5                          # (B, 256,  2,  2)  
        P4 = self.anti_aliasingM4(M4)    # (B, 256,  4,  4)
        P3 = self.anti_aliasingM3(M3)    # (B, 256,  8,  8)
        P2 = self.anti_aliasingM2(M2)    # (B, 256, 16, 16)
        
        # 크기를 P3 기준으로 맞춘다. 
        # [모델구현범위사진/구현1.png]
        P2 = self.avgpool(P2) # 16 x 16 -> 8 x 8
        P4 = self.upsample(P4) # 4 x 4 -> 8 x 8
        P5 = self.upsample4X(P5) # 2 x 2 ->  8 x 8

        # 동일한 사람의 다양한 특징을 종합하여(concat) 다음 프레임에서도 그 사람을 구별할 수 있는 Descriptor를 만들기 위해서이다.
        # 얻을 수 있는 특징 예시
        # P2: 머리의 세부적인 윤곽 --> 채널 256
        # P3: 머리의 전체적인 형태  --> 채널 256
        # P4: 신체와 그 주변의 특징 --> 채널 256
        # P5: 주변 사람과 배경을 포함한 넓은 맥락 --> 채널 256
        # 하나의 위치에서 전부 합쳐 1024개의 특징을 사용할 수 있게 된다. Concat을 사용하는 이유는 서로 다른 특징을 "그대로 모으는 작업"이다.
        
        # 그러면 Fusion은 왜 하는가? (노란색 backbone의 마지막 부분이다.)
        # 1024개 특징을 모아도 모든 특징이 사람을 구별하는데 다 중요한 특징은 아니다. 중요한 것 / 덜 중요한 것
        """
        예를 들어,
            - 머리의 윤곽이 중요한 특징일 수 있음.
            - 옷의 특징이 중요한 특징일 수 있음.
            - 주변 배경은 불필요한 특징일 수 있음.
            - 여러 특징을 조합해야 유용한 정보가 될 수도 있음. 
        
        이러한 특징을 어떻게 조합할지 학습하는 것이 Fusion의 역할이다. 
        """
        # 합성곱을 통해 연결된 특징을 학습하고 융합하는 것이다. 그래서 최종 채널 변화는 1024 → 256으로 된다.
        combined_concat = concat(tensors=[P2, P3, P4, P5], dim=1) #(채널 방향으로 concat한다. 그래서 1)
        feature = self.fusion(combined_concat)
        return feature
    
# 구현 2단계: 밀도맵으로 비교할 위치를 고른다. 
# [모델구현범위사진/구현2.png]
# 초록색 테두리 — Global Density Map 생성
# 주황색 테두리 — Mask 생성 및 "배경 Descriptor 제거"(필요없는 배경은 지운다는 것임.)
# 하늘색 나비모양: Counter이며, 역할은 사람의 밀도를 추정이다. 통과하면 (1, 256, 8, 8) → (1, 1, 8, 8) 이 된다.
# 수식 (3) - Global Density Map 생성. ^Dₜᵖ = counter(Fₜ) ^Dₜ₊δᵍ = counter(Fₜ₊δ) --> 이 크기가 64 x 64이다.
# 논문에서는 사전학습된 밀도 추정 모델을 사용한다. 
# 수식 (4) - 배경 Descriptor 제거 ★ - 중요함.
class GD3AConfiguration(Module):
    def __init__(self):
        super(GD3AConfiguration, self).__init__()
        
        # 노란색 backbone
        self.backbone = FPNConfiguration()

        # 하늘색 나비 모양 Counter
        self.counter = DemoCounter()
            
        # 임계값 τ
        self.tau = 0.005
        
        self.resize_density = Upsample(scale_factor=1/8, mode="bilinear", align_corners=False)
        # 논문의 수식(2)
        # Fₜ = backbone(Fₜ)
        # Fₜ₊δ = backbone(Fₜ₊δ)
    
    def forward_one(self, frame):
        feature = self.backbone(frame)  # 원본: (B, 3, 64, 64) → Backbone출력: (B, 256, 8, 8)
        density = self.counter(frame)   # 원본: (B, 3, 64, 64) → Counter출력: (B, 1, 64, 64)
        
        #이거 하는 이유
        #[모델구현범위사진/밀도값보정1.png] 
        #[모델구현범위사진/밀도값보정2.png]
        # 사람 수는 그대로인데, 이미지 크기를 줄였다는 이유로 인원수가 줄어들면 안 되기 때문에 보정한다. 
        density = self.resize_density(density) * (8 ** 2) #(B, 1, 8, 8) 가로 8배, 세로 8배 축소했기 때문
        
        
        # 수식(4) 한 칸의 True, 또는 False를 그 위치의 256개 채널에 똑같이 적용한다. 
        mask = density > self.tau
        filtered = feature * mask
        return filtered, density, mask
        
    # 두 프레임 처리. 같은 forward_one을 두번 호출한다.
    def forward(self, frame_past, frame_current):
        feature_past = self.forward_one(frame_past)
        feature_current = self.forward_one(frame_current)
        
        return feature_past, feature_current
    
    # 마스크가 True인 위치의 벡터와 좌표를 한 이미지씩 모은다.
    def select_descriptors(self, filtered, mask, batch_idx=0):
        y, x = torch.where(mask[batch_idx, 0])          # 행 y, 열 x
        selected = filtered[batch_idx, :, y, x]         # (256, N)
        descriptors = selected.transpose(0, 1)          # (N, 256)
        xy = torch.stack([x, y], dim=1)                 # (N, 2)
        # descriptors[i]와 xy[i]는 같은 위치의 정보다. N은 선택한 칸 수다.
        return descriptors, xy

#--------------------------------------------------------------------------------------------------------------------------
# Counter 클래스 추가 — 수식 (3)
# 실제 논문 구현에서는 STEERER을 사용하나, 지금은 핵심 구조를 공부하기 위해 흰 점을 사람으로 가정하는 모델을 사용한다.

from torch.nn.functional import interpolate
from torchvision.transforms.functional import gaussian_blur    

class DemoCounter(Module):
    
    def forward(self, frame):

        # RGB 3개 채널의 평균을 구하여 1개 채널로 변환
        dots = frame.mean(dim=1, keepdim=True)

        # 첫번째 논문에서 공부했던 Gaussian 방식
        # 사람의 중심점을 주변으로 퍼뜨려 Density Map 생성
        density = gaussian_blur(dots, kernel_size=25, sigma=4.0)

        return density
    