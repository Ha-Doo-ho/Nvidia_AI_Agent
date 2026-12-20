import torch
from torch import concat
from torch.nn import Module, Sequential, Conv2d, MaxPool2d, BatchNorm2d, ReLU, LazyConvTranspose2d, BCEWithLogitsLoss, Dropout, Upsample, LazyConv2d
# ConvTranspose2d는 딥러닝에서 작은 크기의 특징 맵을 큰 크기로 키우는 Upsampling 연산 계층이다. 다른 말로 Deconvolution 이라고 한다.
# 일반적인 합성곱(Conv2d)이 이미지에서 특징을 추출하며 크기를 줄이는 역할을 한다면, ConvTranspose2d는 그 반대 방향으로 작동한다.
# 이걸 사용하려면 in_channels를 적어야 하는데, 귀찮다. 그래서 더 편리하게 나온 것이 LazyConvTranspose2d이다. 
# 요즘은 Upsample을 사용한다. 


class UNetConfiguration(Module):
    def __init__(self): #forward를 통해 구현됨.
        super(UNetConfiguration, self).__init__()
        
        # Encoder
        self.encoder = Sequential(
            Sequential(
                Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding="same"),
                BatchNorm2d(num_features=64),
                ReLU()
                
                # 가장 보편적인 순서: Conv ➔ BatchNorm ➔ ReLU ➔ MaxPool
            ),
            
            Sequential(
                Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding="same"),
                BatchNorm2d(num_features=128),
                ReLU()
            ),
            
            Sequential(
                Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding="same"),
                BatchNorm2d(num_features=256),
                ReLU()
            ),
            
            Sequential(
                Conv2d(in_channels=256, out_channels=512, kernel_size=3, stride=1, padding="same"),
                BatchNorm2d(num_features=512),
                ReLU()
            )
        )
        
        # MaxPool은 따로 두면 편함.
        self.MaxPool = MaxPool2d(kernel_size=2)
        
        #BottleNeck
        self.bottleneck = Sequential(
            Sequential(
                LazyConv2d(out_channels=1024, kernel_size=3, stride=1, padding="same"),
                ReLU()
            ),
            Sequential(
                LazyConv2d(out_channels=1024, kernel_size=3, stride=1, padding="same"),
                ReLU()
            )
        )
        
        # Decoder
        self.decoder = Sequential(
            Sequential(
                Upsample(scale_factor=2, mode="bicubic", align_corners=True),
                
                LazyConv2d(out_channels=512, kernel_size=3, stride=1, padding="same"),
                BatchNorm2d(num_features=512),
                ReLU(),
                
                LazyConv2d(out_channels=512, kernel_size=3, stride=1, padding="same"), 
                BatchNorm2d(num_features=512),
                ReLU()
            ),
            
            Sequential(
                Upsample(scale_factor=2, mode="bicubic", align_corners=True),
                
                LazyConv2d(out_channels=256, kernel_size=3, stride=1, padding="same"),
                BatchNorm2d(num_features=256),
                ReLU(),
                
                LazyConv2d(out_channels=256, kernel_size=3, stride=1, padding="same"), 
                BatchNorm2d(num_features=256),
                ReLU()
            ),
            
            Sequential(
                Upsample(scale_factor=2, mode="bicubic", align_corners=True),
                
                LazyConv2d(out_channels=128, kernel_size=3, stride=1, padding="same"),
                BatchNorm2d(num_features=128),
                ReLU(),
                
                LazyConv2d(out_channels=128, kernel_size=3, stride=1, padding="same"), 
                BatchNorm2d(num_features=128),
                ReLU()
            ),

            Sequential(
                Upsample(scale_factor=2, mode="bicubic", align_corners=True),
                
                LazyConv2d(out_channels=64, kernel_size=3, stride=1, padding="same"),
                BatchNorm2d(num_features=64),
                ReLU(),
                
                LazyConv2d(out_channels=64, kernel_size=3, stride=1, padding="same"), 
                BatchNorm2d(num_features=64),
                ReLU()
            )
        )
        
        self.final_conv = LazyConv2d(out_channels=1, kernel_size=1, stride=1, padding="same")
        
    def forward(self, x):
        crop1 = self.encoder[0](x)
        x = self.MaxPool(crop1)
        
        crop2 = self.encoder[1](x)
        x = self.MaxPool(crop2)
    
        crop3 = self.encoder[2](x)
        x = self.MaxPool(crop3)
            
        crop4 = self.encoder[3](x)
        x = self.MaxPool(crop4)
        
        
                    
        x = self.bottleneck(x)
        
        
        
        x = self.decoder[0][0](x)
        x = concat(tensors=(x, crop4), dim=1) # batch, channel, row, col이니까 1인데, 만약 batch없으면 0임.
        x = self.decoder[0][1:](x)
        
        x = self.decoder[1][0](x)
        x = concat(tensors=(x, crop3), dim=1)
        x = self.decoder[1][1:](x)
        
        x = self.decoder[2][0](x)
        x = concat(tensors=(x, crop2), dim=1)
        x = self.decoder[2][1:](x)
        
        x = self.decoder[3][0](x)
        x = concat(tensors=(x, crop1), dim=1)
        x = self.decoder[3][1:](x)
        
        x = self.final_conv(x)
        
        return x 