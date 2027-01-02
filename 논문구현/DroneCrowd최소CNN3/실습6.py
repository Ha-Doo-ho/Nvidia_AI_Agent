"""GD³A · DVTrack 핵심 실습 | 식 (1)~(16) | torch, torchvision, scipy
실행은 python GD3A_06_DVTrack.py
외부 가중치를 받지 않는다. DemoCounter는 검은 배경의 흰 점을 사용한다.
단계 5-2와 6은 split_density부터 시작하며, 아래의 복습용 입력은 실제 추론과 분리했다.
"""

import torch
from torch import concat
from torch.nn import Module, Sequential, LazyConv2d, BatchNorm2d, ReLU, AvgPool2d, Upsample, ModuleList, Conv1d, BatchNorm1d, MultiheadAttention
from torch.nn import Parameter, TransformerEncoderLayer, TransformerEncoder, Linear
from torch.nn.functional import max_pool2d
from scipy.optimize import linear_sum_assignment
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


# 식 (3) 흰 점으로 밀도맵을 만드는 실습용 Counter
class DemoCounter(Module):
    def forward(self, frame):
        dots = frame.mean(dim=1, keepdim=True)
        density = gaussian_blur(dots, kernel_size=25, sigma=4.0)
        return density


# 식 (6), (7) Attentional Graph Neural Network
class AGNNLayer(Module):
    def __init__(self):
        super(AGNNLayer, self).__init__()

        self.attention = MultiheadAttention(embed_dim=256, num_heads=4, batch_first=True)

        self.mlp = Sequential(
            Conv1d(in_channels=512, out_channels=512, kernel_size=1),
            BatchNorm1d(num_features=512),
            ReLU(),
            Conv1d(in_channels=512, out_channels=256, kernel_size=1)
        )
        torch.nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, source):
        # 식 (7) MultiheadAttention 입력은 (배치, 위치, 채널)
        query = x.transpose(1, 2)
        context = source.transpose(1, 2)

        message, _ = self.attention(query=query, key=context, value=context, need_weights=False)
        message = message.transpose(1, 2)  # Conv1d 입력은 (배치, 채널, 위치)

        # 식 (6) 기존 특징 256개와 메시지 256개를 연결한다.
        combined = concat(tensors=[x, message], dim=1)

        return x + self.mlp(combined)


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

    def add_position(self, descriptors, xy, map_size):
        # 식 (5) 위치 정보 추가
        height, width = map_size
        center = descriptors.new_tensor([width / 2, height / 2])
        xy = (xy.to(descriptors) - center) / (0.7 * max(width, height))

        x = descriptors.transpose(0, 1).unsqueeze(0)
        xy = xy.transpose(0, 1).unsqueeze(0)
        position = self.position_encoder(xy)
        return x + position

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


# 4-2. 식 (11) 한 쌍의 프레임에서 Dustbin 점수 하나를 구한다.
class DustbinScorePredictor(Module):
    def __init__(self):
        super(DustbinScorePredictor, self).__init__()

        self.cls_token = Parameter(torch.randn(1, 1, 256))
        encoder_layer = TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=1024, batch_first=True, norm_first=True)
        self.transformer = TransformerEncoder(encoder_layer, num_layers=4, enable_nested_tensor=False)
        self.prediction_head = Sequential(
            Linear(in_features=512, out_features=256),
            ReLU(),
            Linear(in_features=256, out_features=1)
        )

    def forward(self, d_past, d_current):
        n = d_past.size(0)
        q = self.cls_token
        x_in = concat([q, d_past.unsqueeze(0), q, d_current.unsqueeze(0)], dim=1)
        x_out = self.transformer(x_in)

        # 논문은 1부터, 파이토치는 0부터 위치를 센다.
        s1 = x_out[:, 0, :]
        s2 = x_out[:, n + 1, :]
        combined = concat([s1, s2], dim=1)
        s = self.prediction_head(combined).squeeze()
        return s


class GD3AConfiguration(Module):
    def __init__(self):
        super(GD3AConfiguration, self).__init__()

        self.backbone = FPNConfiguration()
        self.counter = DemoCounter()
        self.tau = 0.005
        self.resize_density = Upsample(scale_factor=1/8, mode="bilinear", align_corners=False)
        self.agnn = AGNNConfiguration()
        self.dustbin_score_predictor = DustbinScorePredictor()

    def forward_one(self, frame):
        feature = self.backbone(frame)
        density = self.counter(frame)
        density = self.resize_density(density) * (8 ** 2)

        mask = density > self.tau
        filtered = mask * feature

        return filtered, density, mask

    def select_descriptors(self, filtered, mask, batch_idx=0):
        y, x = torch.where(mask[batch_idx, 0, :, :])
        selected = filtered[batch_idx, :, y, x]
        descriptors = selected.transpose(0, 1)
        xy = torch.stack([x, y], dim=1)
        return descriptors, xy

    def forward(self, frame_past, frame_current, batch_idx=0, return_details=False):
        if frame_past.shape != frame_current.shape:
            raise ValueError("두 프레임의 입력 크기를 같게 맞춰 주세요.")

        filtered_past, density_past, mask_past = self.forward_one(frame_past)
        filtered_current, density_current, mask_current = self.forward_one(frame_current)

        desc_past, xy_past = self.select_descriptors(filtered_past, mask_past, batch_idx)
        desc_current, xy_current = self.select_descriptors(filtered_current, mask_current, batch_idx)

        desc_past, desc_current = self.agnn(desc_past, xy_past, desc_current, xy_current, map_size=filtered_past.shape[2:])

        if return_details:
            return desc_past, desc_current, density_past[batch_idx, 0], density_current[batch_idx, 0], xy_past, xy_current
        return desc_past, desc_current


# 식 (10) 오른쪽 한 열과 아래 한 행을 같은 점수로 채운다.
def add_dustbin(scores, s):
    right_column = s.expand(scores.size(0), 1)
    cost_matrix = concat([scores, right_column], dim=1)
    bottom_row = s.expand(1, cost_matrix.size(1))
    cost_matrix = concat([cost_matrix, bottom_row], dim=0)
    return cost_matrix


# 4-3. Figure 5의 OT layer, 식 (9)와 (12)
def sinkhorn(cost_matrix, iterations=100):
    n = cost_matrix.size(0) - 1
    m = cost_matrix.size(1) - 1
    if n < 1 or m < 1 or iterations < 1:
        raise ValueError("양쪽에 Descriptor가 하나 이상 있고 반복 횟수가 1 이상이어야 합니다.")

    # 식 (12) 각 행과 열의 목표 합. 마지막 행과 열은 Dustbin이다.
    a = cost_matrix.new_ones(n + 1, 1)
    b = cost_matrix.new_ones(1, m + 1)
    a[n, 0] = m
    b[0, m] = n

    # 전체 합을 1로 맞춰 로그 공간에서 계산한다.
    log_total = torch.log(a.sum())
    log_a = torch.log(a) - log_total
    log_b = torch.log(b) - log_total
    log_v = torch.zeros_like(log_b)

    for _ in range(iterations):
        log_u = log_a - torch.logsumexp(cost_matrix + log_v, dim=1, keepdim=True)
        log_v = log_b - torch.logsumexp(cost_matrix + log_u, dim=0, keepdim=True)

    # 전체 합을 n + m으로 되돌린다.
    matching_matrix = torch.exp(cost_matrix + log_u + log_v + log_total)
    return matching_matrix


# 5-1. Figure 6, 식 (13)~(15). 한 행마다 상대 프레임의 Descriptor 번호를 반환한다.
def group_wise_association(matching_matrix, top_k=9, threshold=0.1):
    n = matching_matrix.size(0) - 1
    m = matching_matrix.size(1) - 1
    scores = matching_matrix[:n, :m]  # Dustbin 행과 열은 후보에서 제외한다.
    k = min(top_k, n, m)
    matches = torch.full((n,), -1, dtype=torch.long, device=scores.device)

    if k == 0:
        return matches

    for i in range(n):
        j = scores[i, :].argmax()                   # 식 (13) i행의 최고점 열
        top_rows = scores[:, j].topk(k).indices     # 식 (14) j열의 상위 k개 행 번호

        # 식 (15)에 저자 코드의 점수 조건을 적용한다. 실패하면 -1을 유지한다.
        if i in top_rows and scores[i, j] > threshold:
            matches[i] = j

    return matches


# 5-2. 선택된 각 칸의 밀도를 원래 좌표에 한 번만 넣는다.
def split_density(density, xy, matches):
    shared = torch.zeros_like(density)
    separate = torch.zeros_like(density)
    x, y = xy[:, 0], xy[:, 1]
    keep = matches >= 0
    shared[y[keep], x[keep]] = density[y[keep], x[keep]]
    separate[y[~keep], x[~keep]] = density[y[~keep], x[~keep]]
    return shared, separate


# 6. 머리 중심과 Descriptor 좌표는 모두 8×8 격자 기준이다.
def find_heads(density):
    pooled, indices = max_pool2d(density.unsqueeze(0), kernel_size=3, stride=1, padding=1, return_indices=True)
    positions = torch.arange(density.numel(), device=density.device).reshape(density.shape)
    peaks = (indices[0] == positions) & (pooled[0] > 0.1 * density.max())
    y, x = torch.where(peaks)
    return torch.stack([x, y], dim=1)


def nearest_head(xy, centers):
    if len(centers) == 0:
        return torch.full((len(xy),), -1, dtype=torch.long, device=xy.device)
    distance = torch.cdist(xy.float(), centers.float())
    nearest, owners = distance.min(dim=1)  # 식 (16)
    owners[nearest > 1.5] = -1  # 원래 영상의 12픽셀을 격자 간격 8로 나눈 값
    return owners


def vote_for_people(past_heads, current_heads, xy_past, xy_current, matches_past, matches_current):
    past = nearest_head(xy_past, past_heads).tolist()
    current = nearest_head(xy_current, current_heads).tolist()
    votes = torch.zeros(len(past_heads), len(current_heads), dtype=torch.long)

    for i, j in enumerate(matches_past.tolist()):
        if j >= 0 and past[i] >= 0 and current[j] >= 0:
            votes[past[i], current[j]] += 1

    for j, i in enumerate(matches_current.tolist()):
        if i >= 0 and past[i] >= 0 and current[j] >= 0:
            votes[past[i], current[j]] += 1

    return votes


def assign_ids(votes, past_heads, current_heads, past_ids, next_id):
    ids = [None] * len(current_heads)
    if votes.numel() > 0:
        # 저자 공개 코드처럼 이동 거리도 소폭 반영하되 0표인 쌍에는 ID를 넘기지 않는다.
        distance = torch.cdist(past_heads.cpu().float(), current_heads.cpu().float()) * 8
        spatial_bias = 1 / (1 + distance / 10)
        rows, cols = linear_sum_assignment(-(votes * 10 + spatial_bias).numpy())
        for i, j in zip(rows, cols):
            if votes[i, j] > 0:
                ids[j] = past_ids[i]

    for j in range(len(ids)):
        if ids[j] is None:
            ids[j] = next_id
            next_id += 1
    return ids, next_id


class VideoAnalysis:
    def __init__(self, first_density):
        self.density = first_density
        self.total = first_density.sum().item()  # 식 (1) 첫 프레임은 한 번만 더한다.
        self.heads = find_heads(first_density)
        self.ids = list(range(1, len(self.heads) + 1))
        self.next_id = len(self.ids) + 1
        self.paths = {}
        self.frame_index = 0
        self.record_positions()

    def record_positions(self):
        for person_id, (x, y) in zip(self.ids, self.heads.tolist()):
            self.paths.setdefault(person_id, []).append((self.frame_index, x, y))

    def update(self, current_density, xy_past, xy_current, matching_matrix):
        if len(xy_past) == 0 or len(xy_current) == 0:
            matches_past = xy_past.new_full((len(xy_past),), -1, dtype=torch.long)
            matches_current = xy_current.new_full((len(xy_current),), -1, dtype=torch.long)
        else:
            if matching_matrix is None or matching_matrix.shape != (len(xy_past) + 1, len(xy_current) + 1):
                raise ValueError("좌표 개수와 Dustbin을 포함한 매칭 행렬의 크기를 확인하세요.")
            matches_past = group_wise_association(matching_matrix)
            matches_current = group_wise_association(matching_matrix.transpose(0, 1))

        shared_past, outflow = split_density(self.density, xy_past, matches_past)
        shared_current, inflow = split_density(current_density, xy_current, matches_current)
        self.total += inflow.sum().item()  # 식 (1) 이후에는 유입 밀도만 더한다.

        current_heads = find_heads(current_density)
        votes = vote_for_people(self.heads, current_heads, xy_past, xy_current, matches_past, matches_current)
        self.ids, self.next_id = assign_ids(votes, self.heads, current_heads, self.ids, self.next_id)
        self.heads = current_heads
        self.density = current_density
        self.frame_index += 1
        self.record_positions()

        return {
            "shared_past": shared_past, "outflow": outflow,
            "shared_current": shared_current, "inflow": inflow,
            "matches_past": matches_past, "matches_current": matches_current,
            "votes": votes, "ids": self.ids.copy(), "total": self.total
        }


def predict_pair(model, frame_past, frame_current):
    d_past, d_current, past, current, xy_past, xy_current = model(frame_past, frame_current, return_details=True)
    matching_matrix = None
    if d_past is not None:
        scores = torch.matmul(d_past, d_current.transpose(0, 1)) / (d_past.size(1) ** 0.5)
        s = model.dustbin_score_predictor(d_past, d_current)
        matching_matrix = sinkhorn(add_dustbin(scores, s))
    return past, current, xy_past, xy_current, matching_matrix


@torch.no_grad()
def analyze_video(model, frames):
    """frames의 각 원소는 (1, 3, H, W) 크기다. H와 W는 32의 배수로 맞춘다."""
    if len(frames) == 0:
        raise ValueError("프레임이 한 장 이상 필요합니다.")
    model.eval()
    if len(frames) == 1:
        _, density, _ = model.forward_one(frames[0])
        return VideoAnalysis(density[0, 0]), []

    results = []
    for t in range(len(frames) - 1):
        past, current, xy_past, xy_current, matrix = predict_pair(model, frames[t], frames[t + 1])
        if t == 0:
            video = VideoAnalysis(past)
        results.append(video.update(current, xy_past, xy_current, matrix))
    return video, results


# 복습용 두 장면에만 사용하는 점수다. 모델의 예측 경로와 분리했다.
def lesson_matrix():
    scores = torch.zeros(27, 24)
    pairs_a = [(0, 3), (1, 4), (2, 4), (3, 8), (4, 9), (5, 10), (9, 13), (10, 14), (11, 15)]
    pairs_b = [(6, 16), (7, 16), (8, 17), (12, 18), (13, 19), (14, 20), (18, 21), (19, 22), (20, 23)]
    for i, j in pairs_a + pairs_b:
        scores[i, j] = 6.0
    scores[2, 4] = 5.5
    scores[6, 16] = 5.5
    return sinkhorn(add_dustbin(scores, torch.tensor(0.0)))


if __name__ == "__main__":
    torch.manual_seed(11)
    frame_past = torch.zeros(1, 3, 64, 64)
    frame_current = torch.zeros(1, 3, 64, 64)
    for x, y in [(20, 20), (44, 28), (20, 44)]:  # A, B, C
        frame_past[0, :, y, x] = 1.0
    for x, y in [(28, 20), (44, 36), (44, 12)]:  # A, B, D
        frame_current[0, :, y, x] = 1.0

    model = GD3AConfiguration()
    model.eval()
    with torch.no_grad():
        past, current, xy_past, xy_current, matrix = predict_pair(model, frame_past, frame_current)

    predicted = VideoAnalysis(past)
    result = predicted.update(current, xy_past, xy_current, matrix)
    print("[미학습 모델] 매칭된 이전 위치 수", (result["matches_past"] >= 0).sum().item())
    print("미학습 모델의 누적 추정값", round(predicted.total, 4))

    print("\n[복습용 예시] 같은 밀도와 좌표에 설명용 점수를 적용합니다.")
    lesson = VideoAnalysis(past)
    print("이전 머리 좌표와 ID", list(zip(lesson.heads.tolist(), lesson.ids)))
    example = lesson.update(current, xy_past, xy_current, lesson_matrix())
    for name in ("shared_past", "outflow", "shared_current", "inflow"):
        print(name, round(example[name].sum().item(), 4))
    print("첫 밀도 합 + 유입 밀도 합 =", round(lesson.total, 4), "명")
    print("투표 행렬 (행 A, B, C / 열 D, A, B)", example["votes"], sep="\n")
    print("현재 머리 좌표와 ID", list(zip(lesson.heads.tolist(), lesson.ids)))
    print("ID별 이동 경로 (프레임, x, y)", lesson.paths)
