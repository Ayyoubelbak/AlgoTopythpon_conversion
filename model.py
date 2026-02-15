import torch
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, num_classes):
        super(CRNN, self).__init__()

        # ======================
        # CNN - Feature Extractor
        # ======================

        self.cnn = nn.Sequential(

            nn.Conv2d(1, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1)),

            nn.Conv2d(256, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),

            nn.Conv2d(512, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1)),

            # 🔥 IMPORTANT
            nn.AdaptiveAvgPool2d((1, None))
        )

        # ======================
        # RNN - Sequence Modeling
        # ======================

        self.rnn = nn.Sequential(
            nn.LSTM(512, 256, bidirectional=True, batch_first=True),
            nn.LSTM(512, 256, bidirectional=True, batch_first=True)
        )

        # ======================
        # Output Layer
        # ======================

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):

        # CNN
        x = self.cnn(x)

        # x shape: (B, C, H, W)
        b, c, h, w = x.size()

        # On enlève la dimension hauteur
        x = x.squeeze(2)  # (B, C, W)

        # Transpose pour LSTM
        x = x.permute(0, 2, 1)  # (B, W, C)

        # RNN
        x, _ = self.rnn[0](x)
        x, _ = self.rnn[1](x)

        # Linear
        x = self.fc(x)

        # Pour CTC → (W, B, Classes)
        x = x.permute(1, 0, 2)


        return x
