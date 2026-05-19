import logging
import time
from typing import TYPE_CHECKING

import torch
from diffusers.modular_pipelines import PipelineState

from ..blending import EmbeddingBlender
from ..components import ComponentsManager
from ..defaults import (
    apply_mode_defaults_to_state,
    handle_mode_transition,
    prepare_for_mode,
    resolve_input_mode,
)
from ..interface import Pipeline, Requirements
from ..process import postprocess_chunk
from ..utils import Quantization, load_model_config, validate_resolution
from ..wan2_1.components import WanDiffusionWrapper, WanTextEncoderWrapper
from ..wan2_1.lora.mixin import LoRAEnabledPipeline
from ..wan2_1.vace import VACEEnabledPipeline
from .components import StreamDiffusionV2WanVAEWrapper
from .modular_blocks import StreamDiffusionV2Blocks
from .schema import StreamDiffusionV2Config

if TYPE_CHECKING:
    from ..schema import BasePipelineConfig

logger = logging.getLogger(__name__)

DEFAULT_DENOISING_STEP_LIST = [750, 250]


class StreamDiffusionV2Pipeline(Pipeline, LoRAEnabledPipeline, VACEEnabledPipeline):
    @classmethod
    def get_config_class(cls) -> type["BasePipelineConfig"]:
        return StreamDiffusionV2Config

    def __init__(
        self,
        config,
        quantization: Quantization | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        stage_callback=None,
        device_map: dict[str, torch.device] | None = None,
    ):
        from .modules.causal_model import CausalWanModel

        # Multi-GPU device mapping support.
        # device_map keys: "generator" (diffusion model), "vae", "text_encoder"
        # Example: {"generator": cuda:0, "vae": cuda:1, "text_encoder": cuda:1}
        # Falls back to `device` for any component not in device_map.
        if device_map is None:
            device_map = {}
        generator_device = device_map.get("generator", device)
        vae_device = device_map.get("vae", device)
        text_encoder_device = device_map.get("text_encoder", device)

        self._device_map = {
            "generator": generator_device,
            "vae": vae_device,
            "text_encoder": text_encoder_device,
        }
        self._multi_gpu = len(set(self._device_map.values())) > 1

        if self._multi_gpu:
            logger.info(
                f"Multi-GPU mode: generator={generator_device}, "
                f"vae={vae_device}, text_encoder={text_encoder_device}"
            )

        # Validate resolution requirements
        # VAE downsample (8) * patch embedding downsample (2) = 16
        validate_resolution(
            height=config.height,
            width=config.width,
            scale_factor=16,
        )

        model_dir = getattr(config, "model_dir", None)
        generator_path = getattr(config, "generator_path", None)
        text_encoder_path = getattr(config, "text_encoder_path", None)
        tokenizer_path = getattr(config, "tokenizer_path", None)

        model_config = load_model_config(config, __file__)
        base_model_name = getattr(model_config, "base_model_name", "Wan2.1-T2V-1.3B")
        base_model_kwargs = getattr(model_config, "base_model_kwargs", {})
        generator_model_name = getattr(
            model_config, "generator_model_name", "generator"
        )

        # Load generator (diffusion model) -> generator_device
        if stage_callback:
            stage_callback("Loading diffusion model...")
        start = time.time()

        # Always create base CausalWanModel first
        generator = WanDiffusionWrapper(
            CausalWanModel,
            model_name=base_model_name,
            model_dir=model_dir,
            generator_path=generator_path,
            generator_model_name=generator_model_name,
            **base_model_kwargs,
        )

        # Apply VACE wrapper if vace_path is configured (upfront loading)
        # This must happen before LoRA to get correct ordering: LoRA -> VACE -> Base
        generator.model = self._init_vace(
            config, generator.model, device=generator_device, dtype=dtype
        )

        # Initialize optional LoRA adapters on the underlying model.
        generator.model = self._init_loras(config, generator.model)

        if quantization == Quantization.FP8_E4M3FN:
            # Cast before optional quantization
            generator = generator.to(dtype=dtype)

            start = time.time()

            from torchao.quantization.quant_api import (
                Float8DynamicActivationFloat8WeightConfig,
                PerTensor,
                quantize_,
            )

            # Move to target device during quantization
            # Defaults to using fp8_e4m3fn for both weights and activations
            quantize_(
                generator,
                Float8DynamicActivationFloat8WeightConfig(granularity=PerTensor()),
                device=generator_device,
            )

            print(f"Quantized diffusion model to fp8 in {time.time() - start:.3f}s")
        else:
            generator = generator.to(device=generator_device, dtype=dtype)

        # Load text encoder -> text_encoder_device
        if stage_callback:
            stage_callback("Loading text encoder...")
        start = time.time()
        text_encoder = WanTextEncoderWrapper(
            model_name=base_model_name,
            model_dir=model_dir,
            text_encoder_path=text_encoder_path,
            tokenizer_path=tokenizer_path,
        )
        print(f"Loaded text encoder in {time.time() - start:.3f}s")
        text_encoder = text_encoder.to(device=text_encoder_device)

        # Load VAE -> vae_device
        if stage_callback:
            stage_callback("Loading VAE...")
        start = time.time()
        vae = StreamDiffusionV2WanVAEWrapper(
            model_dir=model_dir, model_name=base_model_name
        )
        print(f"Loaded VAE in {time.time() - start:.3f}s")
        vae = vae.to(device=vae_device, dtype=dtype)

        # Create components config — use generator_device as primary for
        # latent allocation (DenoiseBlock creates tensors on components.config.device)
        if stage_callback:
            stage_callback("Initializing pipeline...")
        components_config = {}
        components_config.update(model_config)
        components_config["device"] = generator_device
        components_config["dtype"] = dtype

        components = ComponentsManager(components_config)
        components.add("generator", generator)
        components.add("scheduler", generator.get_scheduler())
        components.add("vae", vae)
        components.add("text_encoder", text_encoder)

        embedding_blender = EmbeddingBlender(
            device=generator_device,
            dtype=dtype,
        )
        components.add("embedding_blender", embedding_blender)

        self.blocks = StreamDiffusionV2Blocks()
        self.components = components
        self.state = PipelineState()
        # These need to be set right now because InputParam.default on the blocks
        # does not work properly
        self.state.set("current_start_frame", 0)
        self.state.set("manage_cache", True)
        self.state.set("kv_cache_attention_bias", 1.0)
        self.state.set("noise_scale", 0.7)
        self.state.set("noise_controller", True)

        self.state.set("height", config.height)
        self.state.set("width", config.width)
        self.state.set("base_seed", getattr(config, "base_seed", 42))

        self.first_call = True
        self.last_mode = None  # Track mode for transition detection

    def prepare(self, **kwargs) -> Requirements | None:
        """Return input requirements based on current mode."""
        return prepare_for_mode(self.__class__, self.components.config, kwargs)

    def __call__(self, **kwargs) -> dict:
        self.first_call, self.last_mode = handle_mode_transition(
            self.state, self.components.vae, self.first_call, self.last_mode, kwargs
        )
        return self._generate(**kwargs)

    def _generate(self, **kwargs) -> dict:
        # Handle runtime LoRA scale updates before writing into state.
        lora_scales = kwargs.get("lora_scales")
        if lora_scales is not None:
            self._handle_lora_scale_updates(
                lora_scales=lora_scales, model=self.components.generator.model
            )
            # Trigger cache reset on LoRA scale updates if manage_cache is enabled
            if self.state.get("manage_cache", True):
                kwargs["init_cache"] = True

        for k, v in kwargs.items():
            self.state.set(k, v)

        # Clear transition from state if not provided to prevent stale transitions
        if "transition" not in kwargs:
            self.state.set("transition", None)

        # Clear video from state if not provided to prevent stale video data
        if "video" not in kwargs:
            self.state.set("video", None)

        # Clear vace_ref_images from state if not provided to prevent encoding on chunks where they weren't sent
        if "vace_ref_images" not in kwargs:
            self.state.set("vace_ref_images", None)

        # Clear extension mode frame images from state if not provided to prevent reuse on non-extension chunks
        if "first_frame_image" not in kwargs:
            self.state.set("first_frame_image", None)
        if "last_frame_image" not in kwargs:
            self.state.set("last_frame_image", None)

        if self.state.get("denoising_step_list") is None:
            self.state.set("denoising_step_list", DEFAULT_DENOISING_STEP_LIST)

        # Apply mode-specific defaults (noise_scale, noise_controller)
        mode = resolve_input_mode(kwargs)
        apply_mode_defaults_to_state(self.state, self.__class__, mode, kwargs)

        if self._multi_gpu:
            self._generate_multi_gpu()
        else:
            _, self.state = self.blocks(self.components, self.state)
        return {"video": postprocess_chunk(self.state.values["output_video"])}

    def _move_state_tensors(self, target_device: torch.device):
        """Move all tensor values in pipeline state to target_device."""
        for key in list(self.state.values.keys()):
            val = self.state.values[key]
            if isinstance(val, torch.Tensor) and val.device != target_device:
                self.state.values[key] = val.to(target_device, non_blocking=True)
            elif isinstance(val, list):
                # Handle lists of tensors (e.g. kv_cache entries)
                for i, item in enumerate(val):
                    if isinstance(item, torch.Tensor) and item.device != target_device:
                        val[i] = item.to(target_device, non_blocking=True)
                    elif isinstance(item, dict):
                        for dk, dv in item.items():
                            if isinstance(dv, torch.Tensor) and dv.device != target_device:
                                item[dk] = dv.to(target_device, non_blocking=True)

    @torch.no_grad()
    def _generate_multi_gpu(self):
        """Execute blocks with cross-device tensor transfers for multi-GPU.

        Device layout:
          - text_encoder: text_encoder_device (cuda:1)
          - VAE encode/decode: vae_device (cuda:1)
          - generator (denoise): generator_device (cuda:0)
          - embedding_blender: generator_device (cuda:0)

        Block execution order (from modular_blocks.py):
          1. text_conditioning     -> text_encoder (text_encoder_device)
          2. embedding_blending    -> embedding_blender (generator_device)
          3. set_timesteps         -> config.device (generator_device)
          4. setup_caches          -> config.device (generator_device)
          5. auto_preprocess_video -> VAE encode (vae_device)
          6. auto_prepare_latents  -> VAE encode (vae_device)
          7. vace_encoding         -> uses existing tensors
          8. denoise               -> generator (generator_device)
          9. clean_kv_cache        -> no model
          10. decode               -> VAE decode (vae_device)
          11. prepare_next         -> no model
        """
        generator_device = self._device_map["generator"]
        vae_device = self._device_map["vae"]

        blocks = self.blocks.sub_blocks
        block_names = list(blocks.keys())

        # Blocks that need tensors on generator_device before execution
        _generator_blocks = {
            "embedding_blending", "set_timesteps", "setup_caches",
            "denoise", "clean_kv_cache", "prepare_next",
        }
        # Blocks that need tensors on vae_device before execution
        _vae_blocks = {
            "text_conditioning", "auto_preprocess_video",
            "auto_prepare_latents", "vace_encoding", "decode",
        }

        for block_name in block_names:
            block = blocks[block_name]

            # Move state tensors to the right device before each block
            if block_name in _vae_blocks:
                self._move_state_tensors(vae_device)
            elif block_name in _generator_blocks:
                self._move_state_tensors(generator_device)

            _, self.state = block(self.components, self.state)
