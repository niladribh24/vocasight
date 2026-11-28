"""
Step 3 - Lip-reading model.

    clip (B, T, 1, 88, 88)
      -> ResNet-18 on every frame       (CNN: what the mouth LOOKS like)   -> (B, T, 512)
      -> 2-layer BiLSTM over time       (LSTM: how the mouth MOVES)        -> (B, T, 512)
      -> mean over time -> dropout -> linear                               -> (B, num_classes)

Quick check:  python src/model.py
"""
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

# Grayscale version of the ImageNet normalisation (mean/std averaged over RGB).
GRAY_MEAN, GRAY_STD = 0.449, 0.226


class LipReader(nn.Module):
    def __init__(self, num_classes, hidden_size=256, num_layers=2, dropout=0.4, pretrained=True):
        super().__init__()

        # --- Per-frame CNN front-end: what the mouth looks like in one frame ---
        cnn = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        # Our crops are grayscale, so make the first conv take 1 channel.
        # Averaging the pretrained RGB filters keeps the ImageNet knowledge.
        old = cnn.conv1
        cnn.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            cnn.conv1.weight.copy_(old.weight.mean(dim=1, keepdim=True))
        cnn.fc = nn.Identity()            # drop the ImageNet classifier -> 512-d features
        self.cnn = cnn

        # --- Temporal model: how the mouth moves across the frames ---
        self.lstm = nn.LSTM(input_size=512, hidden_size=hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)

        # --- Classifier head: one score per phrase ---
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_size, num_classes)

        # Optional (used by the --demo-miracl models): subtract each clip's average CNN feature,
        # so the BiLSTM sees only how the mouth CHANGES, not whose mouth it is.
        self.center_features = False

    def _center(self, feats):
        return feats - feats.mean(dim=1, keepdim=True) if self.center_features else feats

    def forward(self, x):
        """x: (B, T, 1, H, W) float in [0, 1]. Returns logits (B, num_classes)."""
        B, T = x.shape[:2]
        x = (x - GRAY_MEAN) / GRAY_STD

        # Run the CNN on all B*T frames at once, then restore the time axis.
        feats = self.cnn(x.reshape(B * T, *x.shape[2:]))       # (B*T, 512)
        feats = self._center(feats.reshape(B, T, -1))           # (B, T, 512)

        out, _ = self.lstm(feats)                               # (B, T, 2*hidden)
        pooled = out.mean(dim=1)                                # average over time
        return self.classifier(self.dropout(pooled))

    def classify_features(self, feats):
        """BiLSTM + head only, on precomputed CNN features (B, T, 512). Used by train.py --demo."""
        out, _ = self.lstm(self._center(feats))
        return self.classifier(self.dropout(out.mean(dim=1)))

    def replace_head(self, num_classes):
        """Swap the classifier for a new phrase list (used for fine-tuning)."""
        self.classifier = nn.Linear(self.classifier.in_features, num_classes)


def build_model(cfg, num_classes, pretrained=None):
    m = cfg["model"]
    return LipReader(num_classes, m["hidden_size"], m["num_layers"], m["dropout"],
                     m["pretrained"] if pretrained is None else pretrained)


if __name__ == "__main__":
    # Smoke test: a forward pass with random input.
    model = LipReader(num_classes=10, pretrained=False)
    dummy = torch.rand(2, 24, 1, 88, 88)
    logits = model(dummy)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"input {tuple(dummy.shape)} -> logits {tuple(logits.shape)}")
    print(f"parameters: {n_params / 1e6:.1f} M")
