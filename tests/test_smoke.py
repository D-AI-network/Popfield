import torch

from popfield import PopField


def test_forward_shape():
    model = PopField(
        num_nodes=8,
        input_len=12,
        output_len=12,
        in_feat=1,
        d_model=16,
        num_layers=2,
        num_tod=288,
        dropout=0.0,
    )
    x = torch.randn(2, 12, 8, 1)
    tod = torch.tensor([[10], [20]], dtype=torch.long)
    y = model(x, tod)
    assert y.shape == (2, 12, 8, 1)
    assert torch.isfinite(y).all()
