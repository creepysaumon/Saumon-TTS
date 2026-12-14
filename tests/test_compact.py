"""Moteurs classique et expressif allégés : poids compressés, mémoire de travail, son par morceaux."""

import pytest

torch = pytest.importorskip("torch")

from saumon_tts import compact  # noqa: E402


def linear(inputs=256, outputs=512, bias=True):
    torch.manual_seed(0)
    return torch.nn.Linear(inputs, outputs, bias=bias)


@pytest.mark.parametrize("bits, error", [(8, 0.01), (4, 0.08)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compressed_layer_gives_nearly_the_same_result(bits, error, dtype):
    net = torch.nn.Sequential(linear())
    x = torch.randn(3, 256)
    expected = net(x)
    compact.compress(net, bits, dtype)
    got = net(x.to(dtype)).float()
    assert (got - expected).norm() / expected.norm() < error + (0.01 if dtype == torch.bfloat16 else 0)


@pytest.mark.parametrize("bits, share", [(8, 0.27), (4, 0.2)])
def test_compressed_layer_is_small(bits, share):
    net = torch.nn.Sequential(linear(bias=False))
    before = net[0].weight.numel() * 4
    compact.compress(net, bits, torch.bfloat16)
    assert sum(b.numel() * b.element_size() for b in net.buffers()) < before * share


def test_small_layers_and_odd_sizes():
    net = torch.nn.ModuleDict({"petite": linear(16, 16), "impaire": linear(300, 300)})
    compact.compress(net, 4, torch.float32)
    assert isinstance(net["petite"], torch.nn.Linear)
    assert isinstance(net["impaire"], compact.Compact8)  # 300 ne se divise pas en groupes de 32


def test_gpt2_layers_are_compressed():
    Conv1D = pytest.importorskip("transformers.pytorch_utils").Conv1D
    torch.manual_seed(0)
    net = torch.nn.Sequential(Conv1D(512, 256))
    x = torch.randn(2, 5, 256)
    expected = net(x)
    compact.compress(net, 8, torch.float32)
    assert isinstance(net[0], compact.Compact8)
    assert torch.allclose(net(x), expected, atol=0.02)


def test_weights_kept_in_ram_do_not_follow_the_model(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)  # demande une carte graphique
    net = torch.nn.Sequential(linear())
    compact.compress(net, 4, torch.float32)
    x = torch.randn(2, 256)
    expected = net(x)
    compact.keep_in_ram(net)
    assert "0.block" not in dict(net.named_buffers())
    assert torch.equal(net.to("cpu")(x), expected)


# --------------------------------------------------------------------------- classique
def test_classic_memory_keeps_everything():
    pytest.importorskip("transformers")
    from saumon_tts.classic import _short_memory

    memory, seen = _short_memory(steps=8), []
    for size in (5, 1, 1, 1, 1, 12, 1):  # dépasse plusieurs paliers
        keys = torch.randn(1, 2, size, 4)
        seen.append(keys)
        got, values = memory.update(keys, -keys, 0)
        expected = torch.cat(seen, dim=2)
        assert torch.allclose(got, expected, atol=1e-2) and torch.equal(values, -got)
        assert memory.get_seq_length() == expected.shape[2]
    memory.reset()
    assert memory.get_seq_length() == 0


@pytest.mark.parametrize("length", [1, 127, 128, 129, 500])
def test_classic_sound_made_in_pieces_is_the_same(length):
    from saumon_tts.classic import _in_pieces

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv1d(4, 8, 11, padding=25, dilation=5),
                              torch.nn.ConvTranspose1d(8, 1, 16, stride=8, padding=4))
    z = torch.randn(1, 4, length)
    with torch.no_grad():
        whole = net(z)
        pieces = _in_pieces(lambda x, g=None: net(x))(z)
    assert pieces.shape == whole.shape and torch.allclose(pieces, whole, atol=1e-5)


# --------------------------------------------------------------------------- expressif
def test_expressive_memory_grows_with_the_sentence(monkeypatch):
    from saumon_tts import expressive

    monkeypatch.setattr(expressive, "MEMORY_STEPS", 8)
    memory = expressive._growing_memory(type("LM", (), {"layers": [0, 1, 2]})())
    past = [(torch.randn(1, 2, 7, 4), torch.randn(1, 2, 7, 4)) for _ in range(3)]
    memory.fill_caches(past)
    assert memory.kv_cache.shape[4] == 8
    for position in range(7, 20):
        assert memory.step() == position
        memory.get_layer_cache(2)[0][:, :, position] = float(position)
    assert memory.kv_cache.shape[4] == 24
    assert torch.equal(memory.get_layer_cache(1)[1][:, :, :7], past[1][1])
    assert memory.get_layer_cache(2)[0][0, 0, 7:20, 0].tolist() == list(range(7, 20))
    memory.fill_caches(past)  # nouvel essai de la même phrase
    assert memory.current_length == 7 and memory.kv_cache.shape[4] == 8


def test_link_speed_gives_up_after_a_while(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    assert compact.link_speed("cpu", enough=float("inf"), patience=0.05) > 0  # jamais assez rapide
