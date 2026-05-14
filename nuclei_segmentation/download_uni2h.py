"""Downloads and caches UNI2-h weights. Run during container build via --mount=type=secret."""

import os
import sys
import timm
import torch
from huggingface_hub import login

_secret = "/run/secrets/hf_token"
if os.path.exists(_secret):
    token = open(_secret).read().strip()
    print(f"Using token from secret file ({len(token)} chars)")
else:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if token:
        print(f"Using token from environment ({len(token)} chars)")

if not token:
    print("ERROR: no HuggingFace token found.", file=sys.stderr)
    print(
        "  Build with: docker build --secret id=hf_token,env=HF_TOKEN ...",
        file=sys.stderr,
    )
    print(
        "  And ensure HF_TOKEN is exported in your shell before running docker build.",
        file=sys.stderr,
    )
    sys.exit(1)

login(token=token, add_to_git_credential=False)

model = timm.create_model(
    "hf-hub:MahmoodLab/UNI2-h",
    pretrained=True,
    img_size=224,
    patch_size=14,
    depth=24,
    num_heads=24,
    init_values=1e-5,
    embed_dim=1536,
    mlp_ratio=2.66667 * 2,
    num_classes=0,
    no_embed_class=True,
    mlp_layer=timm.layers.SwiGLUPacked,
    act_layer=torch.nn.SiLU,
    reg_tokens=8,
    dynamic_img_size=True,
)
n = sum(p.numel() for p in model.parameters()) / 1e6
print(f"UNI2-h weights cached ({n:.0f} M params).")
