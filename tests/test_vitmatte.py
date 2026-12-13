"""ViTMatte uses separate row and column offsets, even on a rectangular tile."""

import pytest

torch = pytest.importorskip("torch")

from vitmatte.model import Config, VitDetAttention  # noqa: E402


def test_a_rectangular_tile_uses_both_position_tables_in_the_right_direction():
    # One head with a constant query, zero keys and the pixels as values.
    # Only the two relative positions can influence which pixels it favours.
    config = Config(hidden_size=1, num_attention_heads=1)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        attention = VitDetAttention(config, input_size=(2, 2))
        attention.qkv.weight.copy_(torch.tensor([[0.0], [0.0], [1.0]]))
        attention.qkv.bias.copy_(torch.tensor([1.0, 0.0, 0.0]))
        attention.proj.weight.fill_(1)
        attention.proj.bias.zero_()
        attention.rel_pos_h[:, 0] = torch.tensor([2.0, 0.0, -1.0])
        attention.rel_pos_w[:, 0] = torch.tensor([0.0, 5.0, 2.0])
        pixels = torch.arange(6.0).reshape(1, 2, 3, 1)
        actual = attention(pixels)

        # Top-right query: bottom row is one step ahead. Each row's keys
        # are two, one and zero columns behind on the resized width table.
        # Resizing three entries to five samples the fourth at index 1.6.
        columns = torch.tensor([2.0, 0.4 * 5 + 0.6 * 2, 5.0])
        weights = torch.cat((columns, columns + 2)).softmax(dim=0)
        expected = weights @ pixels.flatten()
        torch.testing.assert_close(actual[0, 0, 2, 0], expected)
