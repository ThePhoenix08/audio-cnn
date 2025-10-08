"""
Model architecture for Advanced Music Emotion Recognition
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class AttentionModule(nn.Module):
    def __init__(self, in_channels):
        super(AttentionModule, self).__init__()
        self.conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.conv_out = nn.Conv2d(in_channels // 8, in_channels, kernel_size=1)
        
    def forward(self, x):
        batch, channels, height, width = x.size()
        
        # Channel attention
        avg_pool = F.avg_pool2d(x, (height, width)).view(batch, channels, 1, 1)
        max_pool = F.max_pool2d(x, (height, width)).view(batch, channels, 1, 1)
        
        attention = self.conv_out(F.relu(self.conv(avg_pool + max_pool)))
        attention = torch.sigmoid(attention)
        
        return x * attention


class AdvancedMusicEmotionCNN(nn.Module):
    def __init__(self, num_classes=5, additional_features_dim=87856):
        super(AdvancedMusicEmotionCNN, self).__init__()
        
        # Initial convolution
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual blocks
        self.layer1 = self._make_layer(ResidualBlock, 64, 64, 2)
        self.layer2 = self._make_layer(ResidualBlock, 64, 128, 2, stride=2)
        self.layer3 = self._make_layer(ResidualBlock, 128, 256, 2, stride=2)
        self.layer4 = self._make_layer(ResidualBlock, 256, 512, 2, stride=2)
        
        # Attention modules
        self.attention1 = AttentionModule(128)
        self.attention2 = AttentionModule(256)
        self.attention3 = AttentionModule(512)
        
        # Global pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.global_max_pool = nn.AdaptiveMaxPool2d((1, 1))
        
        # Additional features processing
        self.additional_fc = nn.Sequential(
            nn.Linear(additional_features_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Final classification layers
        self.classifier = nn.Sequential(
            nn.Linear(512 * 2 + 256, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def _make_layer(self, block, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def forward(self, mel_spec, additional_features):
        # Process mel spectrogram
        x = F.relu(self.bn1(self.conv1(mel_spec)))
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.attention1(x)
        x = self.layer3(x)
        x = self.attention2(x)
        x = self.layer4(x)
        x = self.attention3(x)
        
        # Global pooling
        avg_pool = self.global_avg_pool(x).view(x.size(0), -1)
        max_pool = self.global_max_pool(x).view(x.size(0), -1)
        
        # Combine pooling results
        pooled_features = torch.cat([avg_pool, max_pool], dim=1)
        
        # Process additional features
        additional_processed = self.additional_fc(additional_features)
        
        # Combine all features
        combined_features = torch.cat([pooled_features, additional_processed], dim=1)
        
        # Final classification
        output = self.classifier(combined_features)
        
        return output