"""SesquiLSR learned latent lift for the image 3-stage sampler.

SesquiLSR (https://github.com/LoganBooker/SesquiLSR, MIT) upscales image latents at any scale in
[1x, 2x]. Its inference code comes from the installed SesquiLSR custom node; this module only
finds its checkpoints, picks the latent adaptor that matches the sampling model and runs the lift.
"""

import json
import logging
import math
import os
import struct
import sys

import torch

import comfy.latent_formats
import comfy.model_management
import folder_paths

_FOLDER = "latent_upscale_models"
_PACK_PREFIX = "SesquiLSR/"
_MAX_SCALE = 2.0  # the range SesquiLSR is trained for; larger lifts run in several passes

_model_cache = {}


def _pack_dirs():
    """Installed SesquiLSR custom node directories (they hold the sesqui_lsr package and models/)."""
    dirs = []
    for root in folder_paths.get_folder_paths("custom_nodes"):
        try:
            entries = os.listdir(root)
        except OSError:
            continue
        for entry in sorted(entries):
            path = os.path.join(root, entry)
            if os.path.isfile(os.path.join(path, "sesqui_lsr", "__init__.py")):
                dirs.append(path)
    return dirs


def _is_sesqui_checkpoint(path):
    """Cheap check of a safetensors header for SesquiLSR's head layer."""
    try:
        with open(path, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            if length > 16 * 1024 * 1024:
                return False
            header = json.loads(f.read(length))
    except (OSError, ValueError, struct.error):
        return False
    return "head_conv.0.weight" in header


def _checkpoints():
    """Display name -> path of every SesquiLSR checkpoint found."""
    found = {}
    try:
        roots = folder_paths.get_folder_paths(_FOLDER)
    except KeyError:
        roots = []
    for root in roots:
        for dirpath, _, files in os.walk(root):
            for f in sorted(files):
                path = os.path.join(dirpath, f)
                if f.lower().endswith(".safetensors") and _is_sesqui_checkpoint(path):
                    found.setdefault(os.path.relpath(path, root), path)
    for pack in _pack_dirs():
        models = os.path.join(pack, "models")
        if not os.path.isdir(models):
            continue
        for f in sorted(os.listdir(models)):
            path = os.path.join(models, f)
            if f.lower().endswith(".safetensors") and _is_sesqui_checkpoint(path):
                found.setdefault(_PACK_PREFIX + f, path)
    return found


def list_models():
    return sorted(_checkpoints())


def _import_sesqui():
    try:
        import sesqui_lsr
        return sesqui_lsr
    except ImportError:
        pass
    for pack in _pack_dirs():
        if pack not in sys.path:
            sys.path.append(pack)
        try:
            import sesqui_lsr
            return sesqui_lsr
        except ImportError:
            continue
    raise RuntimeError("SelfLift: upscaler_model needs the SesquiLSR custom node "
                       "(https://github.com/LoganBooker/SesquiLSR) installed in custom_nodes.")


def _adaptor(sesqui, latent_format):
    """SesquiLSR adaptor for the model's latent format, plus the family its weights must match."""
    kind = type(latent_format)
    if kind is comfy.latent_formats.Wan21:
        return sesqui.make_identity(16), "wan21"
    if kind is comfy.latent_formats.Flux:
        return sesqui.make_flux(), "flux"
    if kind is comfy.latent_formats.Flux2:
        return sesqui.make_flux2(), "flux2"
    raise ValueError(f"SelfLift: SesquiLSR has no adaptor for the {kind.__name__} latent format "
                     "(supported here: Wan 2.1 / Krea 2 / Qwen Image, Flux / Z-Image, Flux 2).")


def _load(path, dtype):
    key = (path, dtype)
    model = _model_cache.get(key)
    if model is None:
        import comfy.utils
        sesqui = _import_sesqui()
        model = sesqui.load_upscaler(comfy.utils.load_torch_file(path, safe_load=True)).to(dtype=dtype)
        _model_cache.clear()  # ~12 MB each; keep only the one in use
        _model_cache[key] = model
    return model


def make_lifter(model_name, latent_format):
    """Returns lift(z, (H, W)) for SelfLift's paired_lifts. z is the clean latent in ComfyUI's
    LATENT space (after process_out), [B, C, H, W] or [B, C, T, H, W]."""
    checkpoints = _checkpoints()
    if model_name not in checkpoints:
        raise ValueError(f"SelfLift: SesquiLSR checkpoint '{model_name}' not found")
    path = checkpoints[model_name]
    sesqui = _import_sesqui()
    adaptor, family = _adaptor(sesqui, latent_format)
    other = {"wan21": ("flux", "sdxl"), "flux": ("wan", "sdxl"), "flux2": ("wan", "sdxl", "ideogram")}[family]
    lowered = os.path.basename(model_name).lower()
    if any(tag in lowered for tag in other) or (family == "flux" and "flux2" in lowered):
        logging.warning("SelfLift: upscaler '%s' looks trained for another latent family than this "
                        "model's (%s); results will be wrong if so.", model_name, family)

    def lift(z, out_hw):
        device = comfy.model_management.get_torch_device()
        dtype = torch.bfloat16 if comfy.model_management.should_use_bf16(device) else torch.float32
        model = _load(path, dtype)
        channels = z.shape[1]
        if channels != adaptor.external_channels:
            raise ValueError(f"SelfLift: SesquiLSR {family} adaptor expects {adaptor.external_channels} "
                             f"latent channels, got {channels}")
        video = z.ndim == 5
        if video:
            b, c, t, h, w = z.shape
            x = z.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        else:
            x = z
        # several passes when the jump exceeds SesquiLSR's trained 2x range
        ratio = max(out_hw[0] / x.shape[-2], out_hw[1] / x.shape[-1])
        passes = max(1, math.ceil(math.log(max(ratio, 1.0)) / math.log(_MAX_SCALE) - 1e-9))
        sizes = [(round(x.shape[-2] * (out_hw[0] / x.shape[-2]) ** (k / passes)),
                  round(x.shape[-1] * (out_hw[1] / x.shape[-1]) ** (k / passes))) for k in range(1, passes + 1)]
        sizes[-1] = tuple(out_hw)
        model.to(device)
        try:
            y = adaptor.to_vae_latent(x.to(device=device, dtype=torch.float32))
            for hw in sizes:
                y = model(y.to(dtype), adaptor.vae_target_size(hw)).float()
            y = adaptor.from_vae_latent(y)
        finally:
            model.to(comfy.model_management.unet_offload_device())
        if video:
            y = y.reshape(b, t, c, *y.shape[-2:]).permute(0, 2, 1, 3, 4)
        return y.to(device=z.device, dtype=torch.float32)

    return lift
