import random
import numpy as np
from torch.cuda import is_available
import torch
from torch import tensor, cat
from torch.utils.data import TensorDataset, DataLoader, Dataset
from torch.nn import (
    Module, Sequential, Conv2d, ReLU, BatchNorm2d,
    MaxPool2d, Upsample, Softplus, MSELoss, ConvTranspose2d, Sigmoid, BCEWithLogitsLoss 
)
#BCEWithLogitsLoss는 Sigmoid가 포함되어 있다. 원래 BCELoss는 np.where을 적용시켜야 했는데, BCEWithLogitsLoss는 이미 포함되어 잇어서 수치적으로 안정적이며, 실무 권장.

""" 
import torch
import torch.nn as nn

# 1. BCELoss 사용 시 (모델에 Sigmoid 포함)
model_bce = nn.Sequential(
    nn.Linear(10, 1),
    nn.Sigmoid()  # 반드시 필요
)
criterion_bce = nn.BCELoss()

# 2. BCEWithLogitsLoss 사용 시 (모델에 Sigmoid 제외 - 권장)
model_logits = nn.Sequential(
    nn.Linear(10, 1)  # Sigmoid 없이 바로 출력
)
criterion_logits = nn.BCEWithLogitsLoss()

이전 Keras의 CategoricalCrossEntropy를 담당하는 CrossEntropyLoss도 동일하게 최종 출력층의 활성함수를 적지 않고
마지만 LossFunction인 CrossEntropyLoss를 적으면 된다. 
"""

from torch.optim import Adam
from torch.nn.functional import interpolate
from pathlib import Path
from collections import Counter
import os
from PIL import Image
import glob 
import cv2


# 프로젝터 폴더 기준으로 원본 폴더와 결과 폴더를 지정한다.
# IMGS_DIR = "./_data/keggle_dataset1/images"
# MASKS_DIR = "./_data/keggle_dataset1/masks"
# OUTPUT_DIR = "./_data/keggle_dataset1/output"
# TARGET_SIZE = 512

# # 두 폴더에서 TIFF 경로를 찾고, 같은 파일명 순으로 정렬한다. 
# img_paths = glob.glob(os.path.join(IMGS_DIR, "*.tif"))
# mask_paths = glob.glob(os.path.join(MASKS_DIR, "*.tif"))

# img_paths.sort()
# mask_paths.sort()

# 자른 타일을 저장할 output 폴더를 처음 한 번 생성한다.
# os.makedirs(OUTPUT_DIR)
# for i, (img_path, mask_path) in enumerate(zip(img_paths, mask_paths)):
#     # 경로에서 폴더와 확장자를 떼고 원본 파일명만 가져온다.
#     img_filename = os.path.splitext(os.path.basename(img_path))[0] # 베이스이름 기준으로 나눈다. 베이스이름은 가장 마지막 / 뒤에 붙어있는 것이다. .뒤는 확장자이므로 
#     mask_filename = os.path.splitext(os.path.basename(mask_path))[0]
    
#     # 항공사진을 읽고, 마스크는 단일 채널과 정답 번호를 유지해 읽습니다.
#     img = cv2.imread(img_path)
#     mask = cv2.imread(mask_path)

#     assert img_filename == mask_filename and img.shape[:2] == mask.shape[:2]

#     k = 0
#     # 위에서 아래로, 각 줄에서는 왼쪽에서 오른쪽으로 512픽셀씩 이동합니다.
#     for y in range(0, img.shape[0], TARGET_SIZE):
#         for x in range(0, img.shape[1], TARGET_SIZE):
#             img_tile = img[y:y + TARGET_SIZE, x:x + TARGET_SIZE]
#             mask_tile = mask[y:y + TARGET_SIZE, x:x + TARGET_SIZE]

#             # 가장자리에서도 가로·세로가 모두 512픽셀인 타일만 저장합니다.
#             if img_tile.shape[0] == TARGET_SIZE and img_tile.shape[1] == TARGET_SIZE:
#                 out_img_path = os.path.join(OUTPUT_DIR, "{}_{}.jpg".format(img_filename, k))
#                 cv2.imwrite(out_img_path, img_tile)

#                 out_mask_path = os.path.join(OUTPUT_DIR, "{}_{}_m.png".format(mask_filename, k))
#                 cv2.imwrite(out_mask_path, mask_tile)

#             k += 1

#     print("Processed {} {}/{}".format(img_filename, i + 1, len(img_paths)))

# 1. 데이터 
output_dir = Path("./_data/keggle_dataset1/output")
all_image_paths = sorted(output_dir.glob("*.jpg"))

water_paths = []

for image_path in all_image_paths:
    mask_path = image_path.with_name(f"{image_path.stem}_m.png")

    with Image.open(mask_path) as mask:
        labels = np.array(mask.convert("L"))

    water_ratio = (labels == 3).mean()

    # 화면에서 수역을 확인하기 쉽도록 1% 이상인 타일 선택
    if water_ratio >= 0.01:
        water_paths.append(image_path)

print("전체 영상 타일 수:", len(all_image_paths))
print("수역이 1% 이상 포함된 타일 수:", len(water_paths))

if not water_paths:
    raise ValueError(
        "수역 타일을 찾지 못했습니다. 원본 masks와 타일 생성 결과를 확인하세요."
    )

# 여러 구역의 수역 사진을 섞어 최대 64장 사용
random.Random(42).shuffle(water_paths)
image_paths = water_paths[:64]

print("이번 연습에 사용할 타일 수:", len(image_paths))

# 영상 경로와 그에 대응하는 마스크 경로를 한 쌍으로 묶습니다. -> TensorDataset
practice_pairs = [
    (path, path.with_name(f"{path.stem}_m.png"))
    for path in image_paths
]


# 영상 한 장(문제)과 마스크 한 장(답)을 텐서로 변환
def read_pair(image_path, mask_path):
    # 파일 한 쌍을 열어 x와 y를 만듭니다.
    with Image.open(image_path) as image:
        rgb = np.array(image.convert("RGB")) # RGBA --> RGB
    with Image.open(mask_path) as mask: 
        labels = np.array(mask.convert("L")) # RGB --> L

    x = tensor(data=rgb, dtype=torch.float32).permute(2, 0, 1) / 255.0 
    y = tensor(data=(labels == 3), dtype=torch.float32).reshape(1, 512, 512) # 수역이면 1 아니면 0을 반환
    return x, y


class WaterDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    # 같은 인덱스의 영상(문제)과 마스크(답)를 읽고 return x, y 로 한쌍을 반환
    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        return read_pair(image_path, mask_path)


practice_dataset = WaterDataset(practice_pairs)

# 먼저 한 쌍을 직접 꺼내 확인합니다.
x, y = practice_dataset[0]
print("한 쌍:", x.shape, y.shape)

# 그다음 DataLoader가 여러 쌍을 배치로 묶습니다.
practice_loader = DataLoader(practice_dataset, batch_size=4, shuffle=True)
x_batch, y_batch = next(iter(practice_loader))
print("첫 배치:", x_batch.shape, y_batch.shape)

# 2 모델구성
class CustomCNN(Module):
    def __init__(self):
        super().__init__()
        
        self.features = Sequential(
            Sequential(
                Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding="same"),
                ReLU(),
                BatchNorm2d(num_features=8),
                MaxPool2d(kernel_size=2)
            ),
            
            Sequential(
                Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding="same"),
                ReLU(),
                BatchNorm2d(num_features=16),
                MaxPool2d(kernel_size=2)
            ),
            
            Sequential(
                Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding="same"),
                ReLU(),
                BatchNorm2d(num_features=32),
                MaxPool2d(kernel_size=2)
            )
        )
        
        self.fusion2 = Sequential(
            Conv2d(in_channels=32 + 16, out_channels=16, kernel_size=3, padding="same"),
            ReLU()
        )
        
        self.fusion1 = Sequential(
            Conv2d(in_channels=16 + 8, out_channels=8, kernel_size=3, padding="same"),
            ReLU() 
        )
        
        self.final_upsample = Sequential(
            Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            Conv2d(in_channels=8, out_channels=8, kernel_size=3, padding="same"),
            ReLU()
        )
        
        # 각 픽셀의 특징 8개를 수역 점수 하나로 바꿉니다.
        self.water_head = Conv2d(8, 1, kernel_size=1) # 수역이냐 아니냐, 이진분류
    
    def extract_features(self, x):
        f1 = self.features[0](x)   # [B,  8, 256, 256]
        f2 = self.features[1](f1)  # [B, 16, 128, 128]
        f3 = self.features[2](f2)  # [B, 32,  64,  64]    
        
         # f3을 f2와 같은 공간 크기로 확대합니다.
        f3_up = interpolate(
            f3, size=f2.shape[-2:], mode="bilinear", align_corners=False
        )

        # 채널 방향으로 결합한 뒤 48채널을 16채널로 줄입니다.
        fused2 = cat([f3_up, f2], dim=1)
        fused2 = self.fusion2(fused2)

        # fused2를 f1과 같은 공간 크기로 확대합니다.
        fused2_up = interpolate(
            fused2, size=f1.shape[-2:], mode="bilinear", align_corners=False
        )

        # 채널 방향으로 결합한 뒤 24채널을 8채널로 줄입니다.
        fused1 = cat([fused2_up, f1], dim=1)
        fused1 = self.fusion1(fused1)

        # 원래 영상 크기인 512×512로 확대합니다.
        return self.final_upsample(fused1)

    def forward(self, x):
        features = self.extract_features(x)
        return self.water_head(features)
    
if is_available():
    device = "cuda"
else:
    device = "cpu"
    
model = CustomCNN().to(device)

model.eval()
with torch.no_grad():
    pred = model(x_batch.to(device))

print("입력:", x_batch.shape)
print("정답:", y_batch.shape)
print("예측:", pred.shape)


def train(model, device, DataLoader, loss_fn, optimizer):
    model.train()
    
    train_loss = 0
    num_samples = 0
    
    for batch_idx, (x,y) in enumerate(DataLoader):
        
        num_batches = len(DataLoader)
        
        x = x.to(device) # 텐서(Tensor)나 모델을 지정한 장치로 옮겨야 함. 
        y = y.to(device)
        
        pred = model(x)
        loss = loss_fn(pred,y)
        
        train_loss += loss.item()
        
        loss.backward() # 역전파로 loss를 이용해서 오차를 구함. 기울기 계산
        optimizer.step() # 기울기를 이용해서 가중치 업데이트
        optimizer.zero_grad()
        
    train_loss /= num_batches
    print(device)
    return train_loss

def evaluate(device, model, DataLoader, loss_fn):
    num_batches = len(DataLoader)
    eval_loss = 0
    pred_list = []
    
    with torch.no_grad(): #평가할 때는 기울기 계산을 통한 최적화가 이루어지면 안되므로 기울기 계산을 비활성화한다.
        model.eval()
        for batch_idx, (x,y) in enumerate(DataLoader):
            x = x.to(device)
            y = y.to(device)
            
            pred = model(x)
            loss = loss_fn(pred, y)
            
            print("loss 타입: ",type(loss)) # loss도 torch.Tensor 형태이다. 
            
            eval_loss += loss.item()
            print("eval_loss 타입: ", type(eval_loss))
            
            pred_list.append(pred)
        
        # 배치별 평균 손실
        eval_loss /= num_batches
        
        # 배치들을 장수 방향으로 합침
        pred = torch.cat(pred_list, dim=0)
        
        return pred, eval_loss
    
loss_fn = BCEWithLogitsLoss()
optimizer = Adam(model.parameters(), lr=0.001)

practice_eval_loader = DataLoader(
    practice_dataset,
    batch_size=4,
    shuffle=False,
)

epoch = 50

for i in range(epoch):
    train_loss = train(model, device, practice_loader, loss_fn, optimizer)
    pred, eval_loss = evaluate(device, model, practice_eval_loader, loss_fn)

    print(
        f"Epoch {i + 1}/{epoch}, "
        f"train_loss={train_loss:.5f}, "
        f"eval_loss={eval_loss:.5f}"
    )
    print("전체 예측 크기:", pred.shape)

water_probability = torch.sigmoid(pred)
water_mask = water_probability >= 0.5

import matplotlib.pyplot as plt

page = 0
per_page = 3

start = page * per_page
end = min(start + per_page, len(practice_dataset))

if start < 0 or start >= end:
    raise ValueError("표시할 사진이 없습니다. page 값을 줄이세요.")

fig, axes = plt.subplots(
    end - start, 4,
    figsize=(16, 4 * (end - start)),
    squeeze=False,
)

model.eval()
with torch.no_grad():
    for row, index in enumerate(range(start, end)):
        x, y = practice_dataset[index]
        logits = model(x.unsqueeze(0).to(device))

        image = x.permute(1, 2, 0).numpy()
        target = y[0].numpy()
        prediction = (torch.sigmoid(logits)[0, 0] >= 0.5).cpu().numpy()

        overlay = np.zeros((*prediction.shape, 4), dtype=np.float32)
        overlay[prediction] = [0.0, 0.4, 1.0, 0.45]

        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"Original {index}")

        axes[row, 1].imshow(target, cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title(f"Ground truth ({target.mean():.1%} water)")

        axes[row, 2].imshow(prediction, cmap="gray", vmin=0, vmax=1)
        axes[row, 2].set_title("Prediction")

        axes[row, 3].imshow(image)
        axes[row, 3].imshow(overlay)
        axes[row, 3].set_title("Prediction overlay")

        print(
            index,
            practice_dataset.pairs[index][0].name,
            "수역 비율:", f"{target.mean():.1%}",
        )

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

save_dir = Path("E:/Nvidia_AI_Agent/Nvidia_AI_Agent/_save/keras_water_area_result")

n=1
fig.savefig(f"E:/Nvidia_AI_Agent/Nvidia_AI_Agent/_save/keras_water_area_result/water_comparison_{n}.png", dpi=200, bbox_inches="tight")
n+=1

weight_path = save_dir / f"water_model_{n}.pt"
torch.save(model.state_dict(), weight_path)

save_path = save_dir / f"water_comparison_{n}.png"



print("그림 저장:", save_path)
print("가중치 저장:", weight_path)

plt.show()