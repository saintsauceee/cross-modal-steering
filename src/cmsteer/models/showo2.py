"""Show-o2 (showlab/show-o2-7B): one Qwen2.5-7B transformer (28 layers) that generates text autoregressively and images
by flow matching. An image is a grid of Wan2.1 VAE latents in 2x2 patches, read through a dual path (a SigLIP-style
branch and a raw-latent branch, fused) into the same transformer, then a separate 10-layer flow head turns the last
hidden states into velocities. At every denoising step the whole sequence (prompt, a time token, the latent tokens) is
run again, with classifier-free guidance batched as [cond rows; uncond rows].

Steering adds alpha * v_hat to the output of each steered layer of the Qwen2.5 transformer, never the flow head:
  - text generation: the subject phrase on the prompt pass and every generated token, as for the other models;
  - image generation, by `image_site`:
      "gen"    the generated latent tokens at every denoising step (the paper's recipe),
      "prompt" the prompt's caption tokens at every denoising step (the prompt is re-read at each step),
      "both"   both;
    conditional rows only, so the unconditional guidance stream stays unsteered.

Images are read (vector extraction) the way Show-o2 reads them for understanding: VAE latents (posterior mean) through
the dual path at 432 px, after a time token for a clean image (t = 1), inside the understanding prompt; the
representation is the mean over the 729 latent tokens.

Paths: SHOWO2_CKPTS or model_path (holding show-o2-7B, Qwen2.5-7B-Instruct, siglip-so400m-patch14-384,
Wan2.1_VAE.pth); SHOWO2_CODE or code_path (the show-o2 folder of github.com/showlab/Show-o).
"""

from __future__ import annotations

import importlib
import os
import sys
from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image

from cmsteer.models.base import SteerableModel
from cmsteer.steering import TEXT_SITES, Steer, _layer_adds, left_pad, span_mask, steering

SITES = ("gen", "prompt", "both")
UND_SIZE = 432                       # Show-o2's understanding resolution (fixed position embeddings)


def _import_showo2(code: str):
    """Show-o2's `models` and `transport` packages, imported with its folder on the path only while importing."""
    sys.path.insert(0, code)
    try:
        return (importlib.import_module("models"), importlib.import_module("models.misc"),
                importlib.import_module("transport"))
    finally:
        sys.path.remove(code)


class Showo2(SteerableModel):
    name = "showo2"

    def __init__(self, model_path: str | None = None, code_path: str | None = None, device: str = "cuda", *,
                 image_size: int = 432, steps: int = 50, guidance: float = 5.0, time_shift: float = 3.0,
                 image_site: str = "gen"):
        if image_site not in SITES:
            raise ValueError(f"image_site {image_site!r}; use one of {SITES}")
        if image_size % 16:
            raise ValueError("image_size must be a multiple of 16 (8x VAE, 2x2 patches)")
        root = model_path or os.environ["SHOWO2_CKPTS"]
        models, misc, transport = _import_showo2(code_path or os.environ["SHOWO2_CODE"])
        self._transport, self._omni_mask = transport, models.omni_attn_mask_naive
        self.tokenizer, ids = misc.get_text_tokenizer(os.path.join(root, "Qwen2.5-7B-Instruct"), add_showo_tokens=True,
                                                      return_showo_token_ids=True, llm_name="qwen2_5")
        self.ids = dict(ids, pad_id=self.tokenizer.pad_token_id)
        self.net = models.Showo2Qwen2_5.from_pretrained(os.path.join(root, "show-o2-7B"), use_safetensors=False)
        self.net.to(device, torch.bfloat16).eval()
        self.vae = models.WanVAE(vae_pth=os.path.join(root, "Wan2.1_VAE.pth"), dtype=torch.bfloat16, device=device)
        self.image_size, self.steps, self.guidance, self.time_shift = image_size, steps, guidance, time_shift
        self.image_site = image_site

    @property
    def layers(self):
        return list(self.net.showo.model.layers)

    @contextmanager
    def _capture(self):
        """Per-layer outputs of the next forward pass, as {layer: [B, S, hidden]} on the CPU in float32."""
        got: dict[int, torch.Tensor] = {}

        def keep(i):
            def hook(_m, _i, out):
                got[i] = (out[0] if isinstance(out, tuple) else out).detach().float().cpu()
            return hook
        hooks = [layer.register_forward_hook(keep(i)) for i, layer in enumerate(self.layers)]
        try:
            yield got
        finally:
            for h in hooks:
                h.remove()

    def _embed(self, ids):
        return self.net.showo.model.embed_tokens(torch.tensor([ids], device=self.device))

    def _time_token(self, t: float):
        te = self.net.time_embed(torch.tensor([[t]], device=self.device), torch.bfloat16)
        return self.net.time_embed_proj(te) if hasattr(self.net, "time_embed_proj") else te

    # ---- representations ----
    @torch.no_grad()
    def encode_text(self, sentences):
        """Last token of the bare sentence (no chat template), as in the paper."""
        out = []
        for s in sentences:
            ids = self.tokenizer(s, add_special_tokens=False)["input_ids"]
            with self._capture() as got:
                self.net.showo(input_ids=torch.tensor([ids], device=self.device), use_cache=False)
            out.append(torch.stack([got[i][0, -1] for i in range(len(self.layers))]))
        return torch.stack(out)

    def _pixels(self, im: Image.Image, size: int) -> torch.Tensor:
        """Resize the short side, center-crop, scale to [-1, 1]: Show-o2's image_transform."""
        im = im.convert("RGB")
        w, h = im.size
        s = size / min(w, h)
        im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
        w, h = im.size
        left, top = (w - size) // 2, (h - size) // 2
        im = im.crop((left, top, left + size, top + size))
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        return x[None].to(self.device)

    @torch.no_grad()
    def encode_images(self, images):
        """Mean over the image's latent tokens, read as in Show-o2's understanding prompt."""
        net, ids = self.net, self.ids
        tok = lambda s: self.tokenizer(s, add_special_tokens=False)["input_ids"]
        prefix = [ids["bos_id"]] + tok("system\nYou are a helpful assistant.<|im_end|>") + tok("\n<|im_start|>user\n") \
            + [ids["boi_id"]]
        out = []
        for im in images:
            px = self._pixels(im, UND_SIZE)
            lat = self.vae.sample(px.unsqueeze(2), deterministic=True).squeeze(2).to(torch.bfloat16)
            und = net.image_embedder_und(lat) + net.position_embedding(net.image_position_ids)
            und = net.und_trans(und)["last_hidden_state"]
            img = net.fusion_proj(torch.cat([und, net.image_embedder_gen(lat)], dim=-1))       # [1, 729, hidden]
            emb = torch.cat([self._embed(prefix), self._time_token(1.0), img, self._embed([ids["eoi_id"]])], dim=1)
            off, n = len(prefix), img.shape[1] + 1                                            # time token + latents
            mask = self._omni_mask(1, emb.shape[1], torch.tensor([[[off, n]]]), self.device).to(torch.bfloat16)
            with self._capture() as got:
                net.showo(inputs_embeds=emb, attention_mask=mask, use_cache=False)
            out.append(torch.stack([got[i][0, off + 1:off + n].mean(0) for i in range(len(self.layers))]))
        return torch.stack(out)

    # ---- generation ----
    @torch.no_grad()
    def generate_text(self, prompts, spans, steer, max_new_tokens=96, site: str = "paper"):
        """site: which tokens are steered (cmsteer.steering.TEXT_SITES); "paper" is the paper's recipe."""
        if site not in TEXT_SITES:
            raise ValueError(f"site {site!r}; use one of {TEXT_SITES}")
        seqs, masks = [], []
        for p, span in zip(prompts, spans, strict=True):
            text = self.tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                      add_generation_prompt=True)
            ids, m = span_mask(self.tokenizer, text, span)
            seqs.append(ids)
            masks.append(m)
        pad = self.ids["pad_id"]
        ids, attn, mask = left_pad(seqs, masks, pad)
        mask = None if site == "gen" else attn.float() if site == "prompt" else mask
        with steering(self.layers, steer, prompt_mask=mask, steer_decode=site in ("paper", "gen")):
            new = self._greedy(ids.to(self.device), attn.to(self.device), max_new_tokens)
        return [self.tokenizer.decode(row, skip_special_tokens=True).strip() for row in new]

    def _greedy(self, ids, attn, max_new_tokens):
        """Greedy decoding with a key-value cache. Show-o2's Qwen2 hands the attention mask to SDPA unchanged, so the
        masks here are additive 4D float masks and positions are explicit (left padding)."""
        from transformers.cache_utils import DynamicCache

        lm, B, S = self.net.showo, *ids.shape
        neg = torch.finfo(torch.bfloat16).min
        keys = attn.bool()
        allowed = torch.tril(torch.ones(S, S, dtype=torch.bool, device=ids.device))[None] & keys[:, None, :]
        allowed |= torch.eye(S, dtype=torch.bool, device=ids.device)[None]            # pad queries see themselves
        m = torch.zeros(B, 1, S, S, dtype=torch.bfloat16, device=ids.device).masked_fill(~allowed[:, None], neg)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        out = lm(input_ids=ids, attention_mask=m, position_ids=pos, past_key_values=DynamicCache(), use_cache=True)
        eos, pad = self.tokenizer.eos_token_id, self.ids["pad_id"]
        done = torch.zeros(B, dtype=torch.bool, device=ids.device)
        toks = []
        for _ in range(max_new_tokens):
            nxt = out.logits[:, -1].argmax(-1).masked_fill(done, pad)
            toks.append(nxt)
            done |= nxt == eos
            if done.all():
                break
            keys = torch.cat([keys, torch.ones(B, 1, dtype=torch.bool, device=ids.device)], 1)
            m = torch.zeros(B, 1, 1, keys.shape[1], dtype=torch.bfloat16, device=ids.device)
            m = m.masked_fill(~keys[:, None, None], neg)
            pos = pos[:, -1:] + 1
            out = lm(input_ids=nxt[:, None], attention_mask=m, position_ids=pos, past_key_values=out.past_key_values,
                     use_cache=True)
        return torch.stack(toks, 1).tolist()

    def _gen_inputs(self, prompts):
        """Show-o2's t2i sequence [bos, caption, boi, time, latents, eoi, eos] for each caption, then the same with an
        empty caption (guidance), right-padded to the longest row (positions after the image change nothing: the
        mask is causal outside the image block). Returns tokens [2B, L], modality positions [2B, 1, 2], and the
        caption and latent positions of the conditional rows."""
        i = self.ids
        n = (self.image_size // 16) ** 2 + 1                               # latents + the time token
        caps = [self.tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts] + [[]] * len(prompts)
        rows = [[i["bos_id"]] + c + [i["boi_id"]] + [i["img_pad_id"]] * n + [i["eoi_id"], i["eos_id"]] for c in caps]
        L = max(map(len, rows))
        tokens = torch.full((len(rows), L), i["pad_id"], dtype=torch.long)
        for r, row in enumerate(rows):
            tokens[r, :len(row)] = torch.tensor(row)
        offsets = [len(c) + 2 for c in caps]
        mp = torch.tensor([[[o, n]] for o in offsets])
        B = len(prompts)
        cap_pos = torch.zeros(B, L)
        all_pos = torch.zeros(B, L)
        gen_pos = torch.zeros(B, L)
        for b in range(B):
            cap_pos[b, 1:1 + len(caps[b])] = 1
            all_pos[b, :offsets[b]] = 1                                     # bos, caption, boi
            gen_pos[b, offsets[b] + 1:offsets[b] + n] = 1
        return tokens.to(self.device), mp.to(self.device), n, cap_pos, gen_pos, all_pos

    @torch.no_grad()
    def generate_images(self, prompts, steer, seed=42, site: str | None = None, prompt_tokens: str = "caption"):
        """Every image starts from the same noise (seeded per row), so a prompt's steered and unsteered images share
        it regardless of batch composition. prompt_tokens: which tokens the prompt site covers, "caption" or "all"
        (the start token, the caption and the image-start token)."""
        site = site or self.image_site
        if site not in SITES:
            raise ValueError(f"site {site!r}; use one of {SITES}")
        B = len(prompts)
        if prompt_tokens not in ("caption", "all"):
            raise ValueError(f"prompt_tokens {prompt_tokens!r}; use caption or all")
        tokens, mp, n, cap_pos, gen_pos, all_pos = self._gen_inputs(prompts)
        if prompt_tokens == "all":
            cap_pos = all_pos
        mask = self._omni_mask(2 * B, tokens.shape[1], mp, self.device).to(torch.bfloat16)
        lat = self.image_size // 8
        g = torch.Generator().manual_seed(seed)
        z = torch.stack([torch.randn((16, lat, lat), generator=g.manual_seed(seed)) for _ in range(B)])
        z = torch.cat([z, z]).to(self.device, torch.bfloat16)

        where = {"gen": gen_pos, "prompt": cap_pos, "both": gen_pos + cap_pos}[site]
        where = where.to(self.device, torch.bfloat16)[:, :, None]                        # [B, L, 1]
        registered, forwards = [], [0]
        if any(s is not None and s.alpha != 0 for s in steer):
            adds = _layer_adds(self.layers, list(steer), 1e-8, False)       # {layer: [B, hidden]}
            first = min(adds)
            for li, add in adds.items():
                def hook(_m, _i, out, add=add, count=li == first):            # one forward per denoising step
                    h = out[0] if isinstance(out, tuple) else out
                    h[:B] += add[:, None, :] * where
                    forwards[0] += count
                    return None
                registered.append(self.layers[li].register_forward_hook(hook))
        try:
            tr = self._transport.create_transport(path_type="Linear", prediction="velocity", loss_weight=None,
                                                  train_eps=None, sample_eps=None, snr_type="lognorm", do_shift=True,
                                                  seq_len=n)
            sample = self._transport.Sampler(tr).sample_ode(sampling_method="euler", num_steps=self.steps, atol=1e-6,
                                                             rtol=1e-3, reverse=False,
                                                             time_shifting_factor=self.time_shift)
            x = sample(z, self.net.t2i_generate, text_tokens=tokens, attention_mask=mask, modality_positions=mp,
                       output_hidden_states=True, max_seq_len=tokens.shape[1], guidance_scale=self.guidance)[-1]
        finally:
            for h in registered:
                h.remove()
        if registered and forwards[0] == 0:
            raise RuntimeError("steering was requested but no forward pass was steered")
        imgs = self.vae.batch_decode(x[:B].unsqueeze(2)).squeeze(2)
        arr = ((imgs.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(a) for a in arr]
