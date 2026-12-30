import torch
from math import sqrt
from torchvision.ops import box_iou
from torch import tensor

# Anchor 박스 생성 원리에 대한 내용이다. 

# 중심 좌표 (256, 256)를 기준으로 박스 좌표 생성
def make_box(width, height):
    return [
        256 - width / 2,   # 좌측 X
        256 - height / 2,  # 상단 Y
        256 + width / 2,   # 우측 X
        256 + height / 2   # 하단 Y
    ]

# 실제 사람의 정답 박스
ground_truth = tensor([
    make_box(80, 200)
])

# P4의 Anchor 3개
anchors = tensor([
    make_box(128 / sqrt(2), 128 * sqrt(2)),  # 세로형
    make_box(128, 128),                      # 정사각형
    make_box(128 * sqrt(2), 128 / sqrt(2))   # 가로형
])

iou = box_iou(boxes1=anchors, boxes2=ground_truth)
print(iou)


# Ground Truth가 1개이므로 1차원으로 변환
iou = iou[:, 0]

# 처음에는 모두 학습 제외로 초기화
labels = torch.full(size=(3,), fill_value=-1, dtype=torch.long)

# IoU가 0.3 미만이면 배경
labels[iou < 0.3] = 1

# IoU가 0.7 초과이면 객체
labels[iou > 0.7] = 0

# Ground Truth와 IoU가 가장 높은 Anchor도 객체
labels[iou == iou.max()] = 0

print(labels)