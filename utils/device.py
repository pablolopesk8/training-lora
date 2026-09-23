import torch


def get_mps_device() -> torch.device:
    """Valida e retorna o dispositivo MPS (Metal Performance Shaders)."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS não está disponível.")
    return torch.device("mps")
