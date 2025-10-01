"""
Minimal LAVIS models __init__ for LMDrive:
- Export BaseModel first (avoids circular import with registry)
- Export Blip2VicunaDrive (required by LMDrive)
- Guard optional extras
"""

# Make sure BaseModel is available for registry checks
from .base_model import BaseModel

__all__ = ["BaseModel"]

# Required for LMDrive
from .drive_models.drive import Blip2VicunaDrive
__all__.append("Blip2VicunaDrive")

# Optional: diffusion models (skip if diffusers/hf-hub combo not available)
try:
    from .blip_diffusion_models.blip_diffusion import BlipDiffusion  # noqa: F401
    __all__.append("BlipDiffusion")
except Exception as e:
    print("[LAVIS] Skipping optional blip_diffusion imports:", e)

# Optional: img2prompt (skip if spacy / thinc not available)
try:
    from .img2prompt_models.img2prompt_vqa import Img2PromptVQA  # noqa: F401
    __all__.append("Img2PromptVQA")
except Exception as e:
    print("[LAVIS] Skipping optional img2prompt imports:", e)
