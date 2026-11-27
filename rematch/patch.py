import logging
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import torch
from diffusers.models.attention import _chunked_feed_forward

from . import merge
from .utils import init_generator, isinstance_str

logger = logging.getLogger(__name__)

def mer(x: torch.Tensor,cluster_labels: torch.Tensor) -> torch.Tensor:
    B, N, C = x.shape
    num_clusters=cluster_labels.max().item()+1
    out = x.new_zeros(B, num_clusters, C)
    idx = cluster_labels[..., None].expand(-1, -1, C)
    out.scatter_reduce_(1, idx, x, reduce="mean", include_self=False)
    return out

def unmer(x: torch.Tensor,cluster_labels: torch.Tensor) -> torch.Tensor:# x 形状为 (B, K, C)
    gather = merge.mps_gather_workaround if x.device.type == "mps" else torch.gather
    C_cur = x.shape[-1]
    index = cluster_labels.unsqueeze(-1).expand(-1, -1, C_cur)
    out = gather(x, dim=1, index=index)
    return out
def compute_merge(x: torch.Tensor, rematch_info: Dict[str, Any],ratio:float=None) -> Tuple[Callable, ...]:
    
    args = rematch_info["args"]
    if args["is_unet"]:
        original_h, original_w = rematch_info["size"]
        original_tokens = original_h * original_w
        downsample = int(math.ceil(math.sqrt(original_tokens // x.shape[1])))
    else:
        downsample=0

    if downsample <= args["max_downsample"] or args["is_flux"]:
        rematch_info["tim"]+=1

        # Re-init the generator if it hasn't already been initialized or device has changed.
        if args["generator"] is None:
            args["generator"] = init_generator(x.device)
        elif args["generator"].device != x.device:
            args["generator"] = init_generator(x.device, fallback=args["generator"])
        
        use_rand = args["use_rand"]
        def mm(x,ratio):
            r = int(x.shape[1] * ratio)
            return merge.bipartite_soft_matching_random(x, r,
                                                        no_rand=not use_rand, generator=args["generator"])
        r = args["ratio"] if ratio is None else ratio
        # print(r)
        if r == 0:
            return merge.do_nothing,merge.do_nothing
        if args['use_cache']:
            if rematch_info["tim"]<args['cache_time']:
                return rematch_info["latest_m"],rematch_info["latest_u"]
        ratio1=1-math.pow(1-r,1/args['merge_time'])
        c_index=None
        for i in range(args['merge_time']):
            cluster_index=mm(x,ratio1)
            x=mer(x,cluster_index)
            if c_index is None:
                c_index = cluster_index
            else:
                c_index = torch.gather(cluster_index, dim=1, index=c_index)
        def m(x):
            return mer(x,c_index)
        def u(x):
            return unmer(x,c_index)
        rematch_info["latest_m"],rematch_info["latest_u"]=m,u
        rematch_info["tim"]=0
    else:
        m, u = (merge.do_nothing, merge.do_nothing)

    return m,u
def make_diffusers_rematch_block(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    """
    Make a patched class for a diffusers model.
    This patch applies ReMatch to the forward function of the block.
    """
    class ReMatchBlock(block_class):
        # Save for unpatching later
        _parent = block_class
        
        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            encoder_attention_mask: Optional[torch.Tensor] = None,
            timestep: Optional[torch.LongTensor] = None,
            cross_attention_kwargs: Dict[str, Any] = None,
            class_labels: Optional[torch.LongTensor] = None,
            added_cond_kwargs: Optional[Dict[str, torch.Tensor]] = None,
        ) -> torch.Tensor:
            if cross_attention_kwargs is not None:
                if cross_attention_kwargs.get("scale", None) is not None:
                    logger.warning("Passing `scale` to `cross_attention_kwargs` is deprecated. `scale` will be ignored.")

            # Notice that normalization is always applied before the real computation in the following blocks.
            # 0. Self-Attention
            batch_size = hidden_states.shape[0]
            if self.norm_type == "ada_norm":
                norm_hidden_states = self.norm1(hidden_states, timestep)
            elif self.norm_type == "ada_norm_zero":
                norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(
                    hidden_states, timestep, class_labels, hidden_dtype=hidden_states.dtype
                )
            elif self.norm_type in ["layer_norm", "layer_norm_i2vgen"]:
                norm_hidden_states = self.norm1(hidden_states)
            elif self.norm_type == "ada_norm_continuous":
                norm_hidden_states = self.norm1(hidden_states, added_cond_kwargs["pooled_text_emb"])
            elif self.norm_type == "ada_norm_single":
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                    self.scale_shift_table[None] + timestep.reshape(batch_size, 6, -1)
                ).chunk(6, dim=1)
                norm_hidden_states = self.norm1(hidden_states)
                norm_hidden_states = norm_hidden_states * (1 + scale_msa) + shift_msa
            else:
                raise ValueError("Incorrect norm used")

            if self.pos_embed is not None:
                norm_hidden_states = self.pos_embed(norm_hidden_states)

            # 1. Prepare GLIGEN inputs
            cross_attention_kwargs = cross_attention_kwargs.copy() if cross_attention_kwargs is not None else {}
            gligen_kwargs = cross_attention_kwargs.pop("gligen", None)
            
            if self._rematch_info["args"]["merge_attn"]:
                m_a, u_a = compute_merge(norm_hidden_states,self._rematch_info,ratio=self._aratio)
            else:
                m_a, u_a = (merge.do_nothing, merge.do_nothing)
            norm_hidden_states=m_a(norm_hidden_states)
            attn_output = self.attn1(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                attention_mask=attention_mask,
                **cross_attention_kwargs,
            )
            attn_output=u_a(attn_output)

            if self.norm_type == "ada_norm_zero":
                attn_output = gate_msa.unsqueeze(1) * attn_output
            elif self.norm_type == "ada_norm_single":
                attn_output = gate_msa * attn_output

            hidden_states = attn_output + hidden_states
            if hidden_states.ndim == 4:
                hidden_states = hidden_states.squeeze(1)

            # 1.2 GLIGEN Control
            if gligen_kwargs is not None:
                hidden_states = self.fuser(hidden_states, gligen_kwargs["objs"])

            # 3. Cross-Attention
            if self.attn2 is not None:
                if self.norm_type == "ada_norm":
                    norm_hidden_states = self.norm2(hidden_states, timestep)
                elif self.norm_type in ["ada_norm_zero", "layer_norm", "layer_norm_i2vgen"]:
                    norm_hidden_states = self.norm2(hidden_states)
                elif self.norm_type == "ada_norm_single":
                    # For PixArt norm2 isn't applied here:
                    # https://github.com/PixArt-alpha/PixArt-alpha/blob/0f55e922376d8b797edd44d25d0e7464b260dcab/diffusion/model/nets/PixArtMS.py#L70C1-L76C103
                    norm_hidden_states = hidden_states
                elif self.norm_type == "ada_norm_continuous":
                    norm_hidden_states = self.norm2(hidden_states, added_cond_kwargs["pooled_text_emb"])
                else:
                    raise ValueError("Incorrect norm")

                if self.pos_embed is not None and self.norm_type != "ada_norm_single":
                    norm_hidden_states = self.pos_embed(norm_hidden_states)

                attn_output = self.attn2(
                    norm_hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=encoder_attention_mask,
                    **cross_attention_kwargs,
                )
                hidden_states = attn_output + hidden_states
            # 4. Feed-forward
            if self.norm_type == "ada_norm_continuous":
                norm_hidden_states = self.norm3(hidden_states, added_cond_kwargs["pooled_text_emb"])
            elif not self.norm_type == "ada_norm_single":
                norm_hidden_states = self.norm3(hidden_states)

            if self.norm_type == "ada_norm_zero":
                norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]

            if self.norm_type == "ada_norm_single":
                norm_hidden_states = self.norm2(hidden_states)
                norm_hidden_states = norm_hidden_states * (1 + scale_mlp) + shift_mlp
            
            if self._rematch_info["args"]["merge_mlp"]:
                m_m, u_m = compute_merge(norm_hidden_states,self._rematch_info,ratio=self._rratio)
            else:
                m_m, u_m = (merge.do_nothing, merge.do_nothing)
            norm_hidden_states=m_m(norm_hidden_states)
            
            if self._chunk_size is not None:
                # "feed_forward_chunk_size" can be used to save memory
                ff_output = _chunked_feed_forward(self.ff, norm_hidden_states, self._chunk_dim, self._chunk_size)
            else:
                ff_output = self.ff(norm_hidden_states)
            
            ff_output=u_m(ff_output)
            
            if self.norm_type == "ada_norm_zero":
                ff_output = gate_mlp.unsqueeze(1) * ff_output
            elif self.norm_type == "ada_norm_single":
                ff_output = gate_mlp * ff_output

            hidden_states = ff_output + hidden_states
            if hidden_states.ndim == 4:
                hidden_states = hidden_states.squeeze(1)

            return hidden_states


    return ReMatchBlock

def make_flux_single_diffusers_rematch_block(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    """
    Make a patched class for a diffusers model.
    This patch applies ReMatch to the forward function of the block.
    """
    class ReMatchFluxSBlock(block_class):
        # Save for unpatching later
        _parent = block_class
        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            temb: torch.Tensor,
            image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            text_seq_len = encoder_hidden_states.shape[1]
            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

            residual = hidden_states
            norm_hidden_states, gate = self.norm(hidden_states, emb=temb)

            if self._rematch_info["args"]["merge_attn"]:
                m_1, u_1 = compute_merge(norm_hidden_states[:,text_seq_len:,:],self._rematch_info,ratio=self._aratio)
                def m_a(x):
                    return torch.cat([x[:,:text_seq_len,:],m_1(x[:,text_seq_len:,:])],dim=1)
                def u_a(x):
                    return torch.cat([x[:,:text_seq_len,:],u_1(x[:,text_seq_len:,:])],dim=1)
            else:
                m_a, u_a = (merge.do_nothing, merge.do_nothing)
            a,b=image_rotary_emb
            norm_hidden_states=m_a(norm_hidden_states)
            a,b=m_a(a.unsqueeze(0)).squeeze(0),m_a(b.unsqueeze(0)).squeeze(0)

            mlp_hidden_states = self.act_mlp(self.proj_mlp(norm_hidden_states))
            joint_attention_kwargs = joint_attention_kwargs or {}
            attn_output = self.attn(
                hidden_states=norm_hidden_states,
                image_rotary_emb=(a,b),
                **joint_attention_kwargs,
            )

            hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=2)
            gate = gate.unsqueeze(1)
            hidden_states = gate * self.proj_out(hidden_states)
            
            hidden_states=u_a(hidden_states)

            hidden_states = residual + hidden_states
            if hidden_states.dtype == torch.float16:
                hidden_states = hidden_states.clip(-65504, 65504)

            encoder_hidden_states, hidden_states = hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]
            return encoder_hidden_states, hidden_states
    return ReMatchFluxSBlock




def hook_rematch_model(model: torch.nn.Module):
    """ Adds a forward pre hook to get the image size. This hook can be removed with remove_patch. """
    def hook(module, args,kwargs):
        if module._rematch_info['args']['is_unet']:
            module._rematch_info["size"] = (args[0].shape[2], args[0].shape[3])
        else:
            module._rematch_info["size"] = (0,0)
        return None

    model._rematch_info["hooks"].append(model.register_forward_pre_hook(hook,with_kwargs=True))

def make_rematch_pipeline(pipeline_class):
    class ReMatchPipeline(pipeline_class):
        _parent = pipeline_class
        def __call__(self, *args, **kwargs):
            self._rematch_info["tim"]=self._rematch_info["args"]["cache_time"]
            output = super().__call__(*args, **kwargs)
            return output
    return ReMatchPipeline






def apply_patch(
        model: torch.nn.Module,
        ratio: float = 0.5,
        max_downsample: int = 1,
        use_rand: bool = True,
        merge_attn: bool = True,
        merge_mlp: bool = False,
        rlist_attn: List = None,
        rlist_mlp: List = None,
        use_cache: bool = True,
        cache_time: int = 4,
        merge_time: int = 2,
        ):
    """
    Patches a Diffusers pipeline with ReMatch.

    Supported pipelines expose either a UNet with BasicTransformerBlock modules or a transformer with FluxSingleTransformerBlock modules.

    Important args:
     - model: A Diffusers pipeline to patch in place.
     - ratio: Token reduction ratio. Higher values usually improve speed but can reduce visual quality.
     - max_downsample: For UNet pipelines, apply ReMatch to layers with at most this amount of downsampling.
     - use_rand: Whether to use random token partitions for bipartite matching.
     - merge_attn: Whether to merge tokens around attention blocks.
     - merge_mlp: Whether to merge tokens around MLP blocks.
     - rlist_attn, rlist_mlp: Optional per-layer ratios.
     - use_cache: Whether to reuse merge topology for structural inertia.
     - cache_time: How long to reuse cached merge topology.
     - merge_time: Number of cascaded relaxed bipartite matching passes.
    """

    # Make sure the module is not currently patched
    remove_patch(model)

    is_diffusers = isinstance_str(model, "DiffusionPipeline")

    if not is_diffusers:
        raise RuntimeError("Provided model was not a DiffusionPipeline, as expected.")
    else:
        # unet or transformer
        is_unet=hasattr(model, "unet")
        is_flux=hasattr(model, "transformer")
        if not is_unet and not is_flux:
            raise RuntimeError("Provided model was not a DiT or a UNet, as expected.")
        diffusion_model = model.unet if is_unet else model.transformer

    model.__class__=make_rematch_pipeline(model.__class__)
    if is_flux and rlist_attn is None:
        rlist_attn=[ratio]*30+[0]*8
    diffusion_model._rematch_info = {
        "size": None,
        "hooks": [],
        "latest_u": merge.do_nothing,
        "latest_m": merge.do_nothing,
        "tim": 0,
        "args": {
            "ratio": ratio,
            "max_downsample": max_downsample,
            "use_rand": use_rand,
            "generator": None,
            "merge_attn": merge_attn,
            "merge_mlp": merge_mlp,
            "is_unet": is_unet,
            "is_flux": is_flux,
            "use_cache": use_cache,
            "cache_time": cache_time,
            "merge_time": merge_time
        }
    }
    model._rematch_info=diffusion_model._rematch_info
    hook_rematch_model(diffusion_model)
    count=-1
    for _, module in diffusion_model.named_modules():
        if isinstance_str(module, "BasicTransformerBlock"):
            count+=1
            module.__class__ = make_diffusers_rematch_block(module.__class__)
            module._rematch_info = diffusion_model._rematch_info
            module._aratio = None if rlist_attn is None else rlist_attn[count]
            module._rratio = None if rlist_mlp is None else rlist_mlp[count]
        if isinstance_str(module,"FluxSingleTransformerBlock"):
            count+=1
            module.__class__ = make_flux_single_diffusers_rematch_block(module.__class__)
            module._rematch_info = diffusion_model._rematch_info
            module._aratio = None if rlist_attn is None else rlist_attn[count]
    # print(count)
    return model





def remove_patch(model: torch.nn.Module):
    """ Removes a ReMatch patch if it was already applied. """
    # For diffusers
    if model.__class__.__name__=="ReMatchPipeline":
        model.__class__=model._parent
        model = model.unet if hasattr(model, "unet") else model.transformer

        for _, module in model.named_modules():
            if hasattr(module, "_rematch_info"):
                for hook in module._rematch_info["hooks"]:
                    hook.remove()
                module._rematch_info["hooks"].clear()
            if module.__class__.__name__ == "ReMatchBlock":
                module.__class__ = module._parent
            if module.__class__.__name__ == "ReMatchFluxSBlock":
                module.__class__ = module._parent
    
    return model
