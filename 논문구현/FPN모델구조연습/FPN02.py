import torch
from torch import tensor
from torch import softmax
from torch.nn import CrossEntropyLoss

Objectness_P4 = torch.zeros(size=(1, 6, 32, 32))
""" 
[Anchor1의 객체, Anchor1의 배경, Anchor2의 객체, Anchor2의 배경, Anchor3의 객체, Anchor3의 배경]
그 객체 1의 점수를 32 x 32 격자 내부에 박아놓은 것이다. 

Anchor1: 세로형 직사각형
Anchor2: 정사각형
Anchor3: 가로형 직사각형
"""

Objectness_P4[0, : , 10, 10] = tensor([1, 4, 3, 1, 1, 3])

print(Objectness_P4.shape)
print(Objectness_P4[0, : , 10, 10])

B, C, H, W = Objectness_P4.shape
print(B,C,H,W)

# 이렇게 하면 이제 각각의 Anchor을 구별할 수 있게 된다. 
# reshape 하는 이유: 6개의 채널을 Anchor 별로 2개씩 묶어서 이후 Softmax를 각각 적용하기 위함이다. 
x = Objectness_P4.reshape(B, 3, 2, H, W) # 순서대로 (Batch, Anchor, 배경/객체, 행, 열)  이다.
print(x[0, :, :, 10, 10])
""" 
tensor([ [1, 4],      # Anchor 1
         [3, 1],      # Anchor 2
         [1, 3] ])    # Anchor 3
"""
print(x.shape)

x = softmax(input=x, dim=2)
print(x[0, :, :, 10, 10])
""" 
tensor([ [0.0474, 0.9526],      # Anchor 1
         [0.8808, 0.1192],      # Anchor 2
         [0.1192, 0.8808] ])    # Anchor 3
"""