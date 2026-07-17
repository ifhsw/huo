from types import SimpleNamespace

from src.utils.reproducibility import make_grad_scaler


def test_make_grad_scaler_uses_unified_torch_amp_api():
    calls = []
    torch_module = SimpleNamespace(
        amp=SimpleNamespace(
            GradScaler=lambda device, enabled: calls.append((device, enabled)) or "new"
        )
    )

    assert make_grad_scaler(torch_module, enabled=True) == "new"
    assert calls == [("cuda", True)]


def test_make_grad_scaler_falls_back_to_torch_22_cuda_api():
    calls = []

    def incompatible_new_api(*args, **kwargs):
        raise TypeError("old signature")

    torch_module = SimpleNamespace(
        amp=SimpleNamespace(GradScaler=incompatible_new_api),
        cuda=SimpleNamespace(
            amp=SimpleNamespace(
                GradScaler=lambda enabled: calls.append(enabled) or "legacy"
            )
        ),
    )

    assert make_grad_scaler(torch_module, enabled=False) == "legacy"
    assert calls == [False]
