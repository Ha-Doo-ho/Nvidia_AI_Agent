from copy import deepcopy

import torch
from torch import concat, transpose
from torch.nn import (
    Module, Sequential, LazyConv2d, BatchNorm2d, ReLU, AvgPool2d, Upsample,
    ModuleList, Conv1d, BatchNorm1d, MultiheadAttention
)
from torchvision.models import resnet50
from torchvision.transforms.functional import gaussian_blur


class FPNConfiguration(Module):
    def __init__(self):
        super(FPNConfiguration, self).__init__()

        resnet = resnet50(weights=None)

        self.stem = Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu
        )
        self.maxpool = resnet.maxpool

        self.encoder = Sequential(
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        )

        self.lateral5 = Sequential(
            LazyConv2d(out_channels=256, kernel_size=1, stride=1, padding="same"),
            BatchNorm2d(num_features=256),
            ReLU()
        )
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

        self.upsample = Upsample(scale_factor=2, mode="bilinear", align_corners=False)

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
          
        self.avgpool = AvgPool2d(kernel_size=2, stride=2)
        self.upsample4X = Upsample(scale_factor=4, mode="bilinear", align_corners=False)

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
        M4 = self.upsample(M5) + self.lateral4(c4)
        M3 = self.upsample(M4) + self.lateral3(c3)
        M2 = self.upsample(M3) + self.lateral2(c2)

        P5 = M5
        P4 = self.anti_aliasingM4(M4)
        P3 = self.anti_aliasingM3(M3)
        P2 = self.anti_aliasingM2(M2)

        P2 = self.avgpool(P2)
        P4 = self.upsample(P4)
        P5 = self.upsample4X(P5)

        combined_concat = concat(tensors=[P2, P3, P4, P5], dim=1)
        feature = self.fusion(combined_concat)
        return feature

class DemoCounter(Module):
    def forward(self, frame):
        dots = frame.mean(dim=1, keepdim=True)
        density = gaussian_blur(dots, kernel_size=25, sigma=4.0)
        return density

# 구현 3-2 AGNN
# [모델구현범위사진/구현3-2AGNN.png]
# Attentional Graph Neural Network: 시퀀스나 이미지 분석에서 "어텐션으로 중요한 영역·특징을 강조"하는 신경망
# Self-Attention은 같은 프레임을 보니까, 주변 사람들과의 관계 파악을,
# Cross-Attention은 서로 다른 프레임을 보니까, 다른 프레임의 대응 후보 정보 파악을 한다.
class AGNNLayer(Module):
    def __init__(self):
        super(AGNNLayer, self).__init__()

        self.attention = MultiheadAttention(embed_dim=256, num_heads=4, batch_first=True)#num_heads=4인 이유는 저자가 그렇게 하였음.
        # Head 당 특징을 맞아서 처리한다. 헤드가 4개면 1개의 해드당 64개의 특징을 맡아서 처리하는 것이다. 
        
        self.mlp = Sequential(
            Conv1d(in_channels=512, out_channels=512, kernel_size=1),
            BatchNorm1d(num_features=512),
            ReLU(),
            Conv1d(in_channels=512, out_channels=256,kernel_size=1) # 기존 특징 256개와 
        )
        torch.nn.init.zeros_(self.mlp[-1].bias)#학습 초기에 0이 되도록, weight나 bias를 둘 다 0으로 초기화 하는 경우가 있다. 학습 안정화 용도 
        
    def forward(self, x, source):
        # 식 (7)  (배치, 채널, 위치) → (배치, 위치, 채널) MultiHeadAttention을 사용하면 배치, 위치, 채널이 되어서 바꿔야 함.
        # x: 기존특징
        # message: Attention으로 얻은 특징
        # combined: 두 특징을 채널 방향으로 연결. 따라서 in_channels=512이다. 
        # [모델구현범위사진/구현3-3수식(6).png]
        query = x.transpose(1,2)
        context = source.transpose(1,2)
        
        # 수식 (7)
        message, _ = self.attention(
            query=query, key=context, value=context, need_weights=False
        )
        message = message.transpose(1,2) # attention 계산은 배치,채널,위치이니까 다시 원래대로 되돌린 것.
        
        # 수식 (6)
        combined = concat(tensors=[x, message], dim=1) # 기존 특징 256개와 Attention으로 얻은 특징 256개를 Concat 하므로 여기서 채널이 512개가 됨.
        
        return x + self.mlp(combined)
        
# 구현 3-1 Position_encoder-위치정보 인코딩
# [모델구현범위사진/구현3-1AGNNConfiguration.png]
# 기존 Descriptor에는 256개의 시각적 특징이 있다. 여기에 위치 정보를 더하기 위해 좌표도 256개의 숫자로 변환한다.
# 최종 출력은 (1, 256, 27)입니다. 27개의 위치는 그대로 유지하면서, 각각의 좌표를 표현하는 특징의 개수만 256개로 증가시킴.
# 사람의 특징을 256개의 특징으로 표현했으니 위치도 256개의 특징으로 변화시킨 것이다. (이를 더하면 위치 정보가 반영된 사람의 특징이 나오는 것이다.)
class AGNNConfiguration(Module):
    def __init__(self):
        super(AGNNConfiguration, self).__init__()
        
        self.position_encoder = Sequential(    
            Conv1d(in_channels=2, out_channels=32, kernel_size=1),
            BatchNorm1d(num_features=32),
            ReLU(),

            Conv1d(in_channels=32, out_channels=64, kernel_size=1),
            BatchNorm1d(num_features=64),
            ReLU(),
            
            Conv1d(in_channels=64, out_channels=128, kernel_size=1),
            BatchNorm1d(num_features=128),
            ReLU(),
            
            Conv1d(in_channels=128, out_channels=256, kernel_size=1),
            BatchNorm1d(num_features=256),
            ReLU(),
            
            Conv1d(in_channels=256, out_channels=256, kernel_size=1)            
        )
        
        torch.nn.init.zeros_(self.position_encoder[-1].bias)
        
        self.layers = ModuleList(AGNNLayer() for _ in range(18))
        self.final_proj = Conv1d(in_channels=256, out_channels=256, kernel_size=1)
    
    # 구현 3-3
    def add_position(self, descriptors, xy, map_size):
        # 식 (5) 위치 정보 추가
        # [모델구현범위사진/구현3-1AGNNConfiguration.png]
        height, width = map_size
        center = descriptors.new_tensor([width / 2, height / 2])
        xy = (xy.to(descriptors) - center) / (0.7 * max(width, height))

        x = descriptors.transpose(0, 1).unsqueeze(0)
        xy = xy.transpose(0, 1).unsqueeze(0)
        position = self.position_encoder(xy)
        return x + position # [모델구현범위사진/구현3-1AGNNConfiguration.png]
    
    def forward(self, desc_past, xy_past, desc_current, xy_current, map_size):
        if desc_past.size(0) == 0 or desc_current.size(0) == 0:
            return None, None

        past = self.add_position(desc_past, xy_past, map_size)
        current = self.add_position(desc_current, xy_current, map_size)

        for i, layer in enumerate(self.layers):
            if i % 2 == 0:  # Self-Attention
                next_past = layer(past, past)
                next_current = layer(current, current)
            else:           # Cross-Attention
                next_past = layer(past, current)
                next_current = layer(current, past)

            past = next_past
            current = next_current

        # 식 (8) 매칭용 Descriptor
        d_past = self.final_proj(past).squeeze(0).transpose(0, 1)
        d_current = self.final_proj(current).squeeze(0).transpose(0, 1)
        return d_past, d_current

class GD3AConfiguration(Module):
    def __init__(self):
        super(GD3AConfiguration, self).__init__()

        self.backbone = FPNConfiguration()
        self.counter = DemoCounter()
        self.tau = 0.005
        self.resize_density = Upsample(scale_factor=1/8, mode="bilinear", align_corners=False)
        self.agnn = AGNNConfiguration()
        
    def forward_one(self, frame):
        feature = self.backbone(frame)
        density = self.counter(frame)
        density = self.resize_density(density) * (8**2)
        
        mask = density > self.tau
        filtered = mask * feature
        
        return filtered, density, mask
    
    def select_descriptors(self, filtered, mask, batch_idx=0):
        y, x = torch.where(mask[batch_idx, 0, :, :]) # 마스크(1,1,8,8)임. 그래서 첫번째 채널인 0번을 가져오라는 것이다. 여기서 조건을 만족하는 위치(인덱스)만 찾아준다.
        selected = filtered[batch_idx, :, y, x] # 참의 위치(y,x)를 가면 
        descriptors = selected.transpose(0, 1) #행과 열을 교환한다. 한 행이 하나의 descriptor가 되는 것이다. 
        xy = torch.stack([x, y], dim=1)
        return descriptors, xy 
        # xy: 위치정보, descriptors: 시각적 특징
        
        
    def forward(self, frame_past, frame_current, batch_idx=0):
        if frame_past.shape != frame_current.shape:
            raise ValueError("두 프레임의 입력 크기를 같게 맞춰라") 
        
        filtered_past, _, mask_past = self.forward_one(frame_past)
        filtered_current, _, mask_current = self.forward_one(frame_current)
        
        desc_past, xy_past = self.select_descriptors(filtered_past, mask_past, batch_idx)
        desc_current, xy_current = self.select_descriptors(filtered_current, mask_current, batch_idx)
        
        # AGNN에 이전 프레임에 마스크를 통과했을 때의 특징값, 위치값 / 현재 프레임에 마스크를 통과했을 때의 특징값, 위치값을 집어넣는다.
        desc_past, desc_current = self.agnn(
            desc_past, xy_past,
            desc_current, xy_current,
            map_size=filtered_past.shape[2:]
        )
        
        return desc_past, desc_current

if __name__ == "__main__":
    torch.manual_seed(11)
    frame_past = torch.zeros(1, 3, 64, 64)
    frame_current = torch.zeros(1, 3, 64, 64)

    for x, y in [(44, 28), (20, 20), (20, 44)]:
        frame_past[0, :, y, x] = 1.0

    for x, y in [(44, 36), (28, 20), (44, 12)]:
        frame_current[0, :, y, x] = 1.0

    model = GD3AConfiguration()
    model.eval()

    with torch.no_grad():
        d_past, d_current = model(frame_past, frame_current)

    if d_past is None:
        print("한쪽 프레임에서 선택한 위치가 없어 비교를 건너뜁니다.")
    else:
        print("이전 프레임 Descriptor", tuple(d_past.shape))
        print("현재 프레임 Descriptor", tuple(d_current.shape))

        # 4-1. 식 (10)의 유사도 행렬 S와 저자 구현의 점수 보정
        # 이전 프레임과 현재 프레임을 내적(행렬곱)하여 유사도 행렬 S를 만든다.
        # 초록색 테두리 부분을 구현하려는 것이다.
        # AGNN을 통과하면서 외형, 위치, 주변 사람들과의 관계가 반영된 Descriptor가 생성되었다.
        # 이제 두 프레임의 Descriptor을 전부 서로 비교(내적)하여 얼마나 유사한지, 그 유사도 점수를 구하는 것이다. 
        # [모델구현범위사진/구현4-1유사도행렬생성.png]
        # [모델구현범위사진/구현4-1벡터내적.png]
        # [모델구현범위사진/구현4-1결과.png]
        sim_matrix = torch.matmul(d_past, d_current.transpose(0, 1))
        # 예를 들어 sim_matrix[0, 0] = 17이라면 이전 프레임의 첫 번째 Descriptor와 
        # 현재 프레임의 첫 번째 Descriptor를 내적한 결과가 17이라는 뜻
        
        #[모델구현범위사진/구현4-1유사도점수보정.png]
        """ 
        Cross-Attention — 내적을 통해 상대 프레임의 정보를 참고하고 자신의 특징을 개선한다.
        Similarity Matrix — 개선된 특징끼리 내적하여 매칭에 사용할 유사도 점수를 구한다.
        """
        scores = sim_matrix / (d_past.size(1) ** 0.5)

        print("유사도 행렬 S", tuple(sim_matrix.shape))
        print("보정한 유사도 행렬의 왼쪽 위 3행 3열", scores[:3, :3], sep="\n")
        