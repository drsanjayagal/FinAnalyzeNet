import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalConvBlock(nn.Module):
    """Residual block for TCN with 'same' padding to keep length constant."""
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.2):
        super().__init__()
        # 'same' padding ensures output length equals input length (for stride=1)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               padding='same', dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               padding='same', dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        # Residual projection if dimensions change
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.dropout(out)
        res = self.residual(x)          # now same length as conv output
        out = out + res
        return self.relu(out)


class TCNEncoder(nn.Module):
    def __init__(self, input_dim, num_blocks=6, kernel_size=3, filters=64,
                 dilations=None, dilation_factors=None, dropout=0.2):
        super().__init__()
        if dilation_factors is not None:
            dilations = dilation_factors
        elif dilations is None:
            dilations = [1, 2, 4, 8, 16, 32]
        self.blocks = nn.ModuleList()
        for i, d in enumerate(dilations[:num_blocks]):
            in_ch = input_dim if i == 0 else filters
            self.blocks.append(TemporalConvBlock(in_ch, filters, kernel_size, d, dropout))
        self.out_dim = filters

    def forward(self, x):
        # x: (batch, seq_len, features) -> (batch, features, seq_len)
        out = x.permute(0, 2, 1)
        for block in self.blocks:
            out = block(out)
        return out.permute(0, 2, 1)   # back to (batch, seq_len, filters)


class BiLSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_sizes=[256,128,64], num_layers=3, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_sizes[0], num_layers=num_layers,
                            batch_first=True, bidirectional=True, dropout=dropout)
        self.proj = nn.Linear(hidden_sizes[0]*2, hidden_sizes[-1])
        self.out_dim = hidden_sizes[-1]

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.proj(out)
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim, num_heads=8, key_dim=64):
        super().__init__()
        self.attention = nn.MultiheadAttention(input_dim, num_heads, batch_first=True)
        self.out_dim = input_dim

    def forward(self, x):
        attn_out, _ = self.attention(x, x, x)
        return attn_out


class GatedFusion(nn.Module):
    def __init__(self, dim, gate_activation='sigmoid'):
        super().__init__()
        self.gate = nn.Linear(3 * dim, 3)
        self.activation = torch.sigmoid if gate_activation == 'sigmoid' else torch.softmax

    def forward(self, h_tcn, h_lstm, h_attn):
        concat = torch.cat([h_tcn, h_lstm, h_attn], dim=-1)
        g = self.gate(concat)
        g = self.activation(g)
        out = g[..., 0:1] * h_tcn + g[..., 1:2] * h_lstm + g[..., 2:3] * h_attn
        return out


class FinAnalyzeNet(nn.Module):
    def __init__(self, input_dim, tcn_cfg, lstm_cfg, attn_cfg, fusion_cfg, output_horizons=[1]):
        super().__init__()
        self.tcn = TCNEncoder(input_dim, **tcn_cfg)
        self.lstm = BiLSTMEncoder(self.tcn.out_dim, **lstm_cfg)
        self.attn = MultiHeadAttention(self.tcn.out_dim, **attn_cfg)
        self.fusion = GatedFusion(self.tcn.out_dim, **fusion_cfg)

        self.output_heads = nn.ModuleList([
            nn.Linear(self.tcn.out_dim, 1) for _ in output_horizons
        ])

    def forward(self, x):
        h_tcn = self.tcn(x)
        h_lstm = self.lstm(h_tcn)
        h_attn = self.attn(h_tcn)
        h_fused = self.fusion(h_tcn, h_lstm, h_attn)

        last = h_fused[:, -1, :]
        preds = [head(last).squeeze(-1) for head in self.output_heads]
        return preds


if __name__ == "__main__":
    model = FinAnalyzeNet(
        input_dim=20,
        tcn_cfg={'num_blocks':3, 'kernel_size':3, 'filters':64, 'dilation_factors':[1,2,4]},
        lstm_cfg={'hidden_sizes':[128,64], 'num_layers':2},
        attn_cfg={'num_heads':4, 'key_dim':64},
        fusion_cfg={'gate_activation':'sigmoid'},
        output_horizons=[1,5]
    )
    dummy = torch.randn(8, 60, 20)
    outs = model(dummy)
    for i, o in enumerate(outs):
        print(f"Horizon {[1,5][i]}: shape {o.shape}")