class CandidateModel(nn.Module):
    def __init__(self, n_channels=23, n_times=2000, n_classes=3):
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)

        self.stem = ElectrodeStem(
            self.n_channels, c1=6, short_kernel=9, filters=32, drop=0.25
        )
        self.stages = PyramidalStages(32, w1=48, w2=64, w3=80, drop=0.25)
        self.pool = MultiStatPool()
        feat_dim = 3 * 80
        self.norm = nn.BatchNorm1d(feat_dim, momentum=0.1)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(feat_dim, self.n_classes)

        # Prior buffer and initialization omitted.
    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)                        # [B, 1, C, T]
        elif x.dim() == 4 and x.shape[1] != 1:
            x = x.permute(0, 3, 1, 2)                 # [B, C, T, 1] -> [B, 1, C, T]

        h = self.stem(x)                              # [B, 32, 1, T]
        s3, _ = self.stages(h)                        # [B, 80, 1, Tp]
        feats = self.pool(s3)                         # [B, 240]
        feats = self.drop(self.norm(feats))
        return self.fc(feats)                         # [B, n_classes]
