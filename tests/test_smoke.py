import torch

from popfield import PopField


def test_pems_forward_shape():
    model = PopField(
        num_nodes=8,
        input_len=12,
        output_len=12,
        in_feat=1,
        d_model=16,
        num_layers=2,
        num_tod=288,
        dropout=0.0,
        use_flow_projection=True,
    )
    x = torch.randn(2, 12, 8, 1)
    tod = torch.tensor([[10], [20]], dtype=torch.long)
    y = model(x, tod)
    assert y.shape == (2, 12, 8, 1)
    assert torch.isfinite(y).all()


def test_grid_forward_shape():
    model = PopField(
        num_nodes=8,
        input_len=6,
        output_len=1,
        in_feat=1,
        d_model=16,
        num_layers=2,
        num_tod=48,
        dropout=0.0,
        use_flow_projection=False,
    )
    x = torch.randn(2, 6, 8, 1)
    tod = torch.tensor([[10], [20]], dtype=torch.long)
    y = model(x, tod)
    assert y.shape == (2, 1, 8, 1)
    assert torch.isfinite(y).all()
    assert model.flow_proj is None
