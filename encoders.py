import torch
import torch.nn.functional as F
import config as C

IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

def _norm3(x, mean, std, scale=255.0):
    x = x.float().div(scale).unsqueeze(1).repeat(1, 3, 1, 1)
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s

def _find_norm(t):
    if hasattr(t, "mean") and hasattr(t, "std"):
        return tuple(t.mean), tuple(t.std)
    for child in getattr(t, "transforms", []) or []:
        r = _find_norm(child)
        if r:
            return r
    return None

def _open_clip_text(model, tok, device):
    @torch.no_grad()
    def text(prompts):
        z = model.encode_text(tok(prompts).to(device)).float()
        return F.normalize(z, dim=-1)
    return text

def build(name, device):
    if name in ("resnet50_in", "densenet121_in"):
        import torchvision.models as tvm
        if name == "resnet50_in":
            m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
            m.fc = torch.nn.Identity()
        else:
            m = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1)
            m.classifier = torch.nn.Identity()
        m = m.eval().to(device)
        return {"img": lambda x: m(_norm3(x, IMNET_MEAN, IMNET_STD)), "text": None, "logit_scale": None}

    if name == "dinov2_b":
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/dinov2-base").eval().to(device)
        return {"img": lambda x: m(pixel_values=_norm3(x, IMNET_MEAN, IMNET_STD)).pooler_output,
                "text": None, "logit_scale": None}

    if name == "xrv_mimic":
        import torchxrayvision as xrv
        m = xrv.models.DenseNet(weights="densenet121-res224-mimic_ch").eval().to(device)

        return {"img": lambda x: m.features2(x.float().div(255).mul(2048).sub(1024).unsqueeze(1)),
                "text": None, "logit_scale": None}

    if name in ("clip_b16", "biomedclip"):
        import open_clip
        if name == "clip_b16":
            m, _, pre = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
            tok = open_clip.get_tokenizer("ViT-B-16")
        else:
            hub = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
            m, pre = open_clip.create_model_from_pretrained(hub)
            tok = open_clip.get_tokenizer(hub)
        m = m.eval().to(device)
        mean, std = _find_norm(pre) or (CLIP_MEAN, CLIP_STD)
        print(f"{name}: normalisation mean={mean} std={std}")
        return {"img": lambda x: m.encode_image(_norm3(x, mean, std)),
                "text": _open_clip_text(m, tok, device),
                "logit_scale": float(m.logit_scale.exp().item())}

    if name == "chexzero":
        import open_clip
        path = C.PATHS["chexzero_weights"]
        if not path:
            raise SystemExit("Set CHEXZERO_WEIGHTS to the CheXzero .pt file to use this encoder")
        m = open_clip.create_model("ViT-B-32-quickgelu", pretrained=None)
        sd = torch.load(path, map_location="cpu")
        sd = sd.get("state_dict", sd)
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()
              if k not in ("input_resolution", "context_length", "vocab_size")}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing:
            raise SystemExit(f"CheXzero weights did not match: missing {missing[:5]} ...")
        m = m.eval().to(device)
        tok = open_clip.get_tokenizer("ViT-B-32")

        img = lambda x: m.encode_image(_norm3(x, (101.48761,) * 3, (83.43944,) * 3, scale=1.0))
        return {"img": img, "text": _open_clip_text(m, tok, device),
                "logit_scale": float(m.logit_scale.exp().item())}

    raise ValueError(name)
