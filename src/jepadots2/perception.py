"""Strictly load the published V-JEPA 2.1 and JEPA-WAM base VLM assets."""
import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


def load_vision_module(source):
    path = Path(source) / "prismatic/models/backbones/vision/vjepa"
    name = "jepadots2_external_vjepa"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path / "__init__.py",
                                                      submodule_search_locations=[str(path)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name + ".vision_transformer"]


class FrozenVision(nn.Module):
    def __init__(self, checkpoint, source, chunk_size=16):
        super().__init__()
        self.chunk_size = chunk_size
        module = load_vision_module(source)
        self.encoder = module.vit_large(
            img_size=(384, 384), patch_size=16, num_frames=16, tubelet_size=2,
            use_sdpa=True, use_silu=False, wide_silu=True, uniform_power=False,
            use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
            out_layers=[17, 23])
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        key = next(k for k in ["target_encoder", "ema_encoder", "encoder"] if k in payload)
        state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in payload[key].items()}
        self.encoder.load_state_dict(state, strict=True)
        self.requires_grad_(False)
        self.encoder.to(dtype=torch.bfloat16).eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.loaded_checkpoint_key = key

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, images):
        # uint8 [B,T,V,3,H,W]. Single-image path; NEVER encode history as a video.
        shape = images.shape[:3]
        if images.ndim != 6 or images.shape[3] != 3:
            raise ValueError("Expected RGB [B,T,V,3,H,W]")
        images = images.flatten(0, 2)
        outputs = []
        for chunk in images.split(self.chunk_size):
            x = chunk.to(device=self.mean.device, dtype=torch.float32) / 255.0
            x = F.interpolate(x, size=(384, 384), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
            x = ((x - self.mean) / self.std).to(dtype=next(self.encoder.parameters()).dtype)
            layers = self.encoder(x.unsqueeze(2))
            if len(layers) != 2 or layers[0].shape[1:] != (576, 1024):
                raise ValueError("Unexpected V-JEPA layer output shape")
            outputs.append(torch.cat(layers, -1))
        return torch.cat(outputs, 0).reshape(*shape, 576, 2048)


class VisualLanguage(nn.Module):
    def __init__(self, base_checkpoint, tokenizer_path, rank=32, alpha=64,
                 gradient_checkpointing=True):
        super().__init__()
        from transformers import AutoConfig, AutoTokenizer, Qwen2Model
        from peft import LoraConfig, TaskType, get_peft_model
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        payload = torch.load(base_checkpoint, map_location="cpu", weights_only=True, mmap=True)["model"]
        state = payload["llm_backbone"]
        config = AutoConfig.from_pretrained(tokenizer_path, local_files_only=True)
        config.vocab_size = state["llm.model.embed_tokens.weight"].shape[0]
        config.use_cache = False
        config._attn_implementation = "sdpa"
        llm = Qwen2Model(config)
        llm.load_state_dict({k.removeprefix("llm.model."): v for k, v in state.items()
                             if k.startswith("llm.model.")}, strict=True)
        llm.requires_grad_(False)
        llm.to(dtype=torch.bfloat16)
        self.llm = get_peft_model(llm, LoraConfig(
            r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type=TaskType.FEATURE_EXTRACTION))
        if gradient_checkpointing:
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.projector = nn.Sequential(nn.Linear(1024, 896), nn.GELU(), nn.Linear(896, 896))
        self.projector.load_state_dict({k.removeprefix("projector."): v for k, v in payload["projector"].items()}, strict=True)
        self.projector.requires_grad_(False)
        self.projector.to(dtype=torch.bfloat16)
        self._tokens = {}

    def tokenize_instruction(self, instruction):
        instruction = instruction.strip().lower()
        if not instruction:
            raise ValueError("Empty instruction")
        if instruction in self._tokens:
            return self._tokens[instruction]
        prefix = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
                  "<|im_end|>\n<|im_start|>user\nWhat action should the robot take to ")
        suffix = "?<|im_end|>\n<|im_start|>assistant\n <|im_end|><|endoftext|>"
        tokenized = self.tokenizer(prefix + instruction + suffix, return_offsets_mapping=True,
                                   add_special_tokens=True)
        word_indices = [i for i, (start, end) in enumerate(tokenized["offset_mapping"])
                        if end > len(prefix) and start < len(prefix) + len(instruction)]
        if not word_indices:
            raise ValueError("Tokenizer did not identify instruction words")
        ids = tokenized["input_ids"] + [151386] * 64
        self._tokens[instruction] = (ids, word_indices)
        return ids, word_indices

    def forward(self, current_features, instructions):
        b, v, n, _ = current_features.shape
        encoded = [self.tokenize_instruction(s) for s in instructions]
        device = current_features.device
        length = max(len(ids) for ids, _ in encoded)
        ids = torch.full((b, length), self.tokenizer.pad_token_id, dtype=torch.long, device=device)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        for i, (row, _) in enumerate(encoded):
            ids[i, :len(row)] = torch.tensor(row, device=device)
            valid[i, :len(row)] = True
        with torch.no_grad():
            visuals = self.projector(current_features[..., 1024:]).reshape(b, v*n, 896)
            text = self.llm.get_input_embeddings()(ids)
            inputs = torch.cat([text[:, :1], visuals, text[:, 1:]], dim=1)
        full_valid = torch.cat([valid[:, :1], torch.ones(b, v*n, dtype=torch.bool, device=device), valid[:, 1:]], dim=1)
        hidden = self.llm(inputs_embeds=inputs, attention_mask=full_valid, use_cache=False).last_hidden_state
        longest = max(len(indices) for _, indices in encoded)
        gathered, masks = [], []
        for i, (_, indices) in enumerate(encoded):
            # Insertion follows the base VLM: visual tokens appear after the first token.
            positions = torch.tensor([j + v*n if j >= 1 else j for j in indices], device=device)
            row = hidden[i].index_select(0, positions)
            gathered.append(F.pad(row, (0, 0, 0, longest - len(indices))))
            masks.append(torch.arange(longest, device=device) < len(indices))
        return torch.stack(gathered), torch.stack(masks)
