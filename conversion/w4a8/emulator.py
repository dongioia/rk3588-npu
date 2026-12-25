# SPDX-License-Identifier: MIT
"""PyTorch FP32 emulation of the NPU's W4A8/W8A8 arithmetic on Qwen3.5-4B.

Weights are the codes and scales the NPU runs, expanded to floating point. With `a8` set, the input of
every Linear layer is rounded per token with a symmetric max/127 step, as the engine does. Single
matrices can be replaced by the original weights expressed in the same rotated basis (see rotate.py).
"""
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from checkpoint import npu_tensors

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)
_START = time.time()


def log(*args):
    print(f"[{time.time() - _START:.0f}s]", *args, flush=True)


def load_originals(work):
    """The rotated original weights written by rotate.py."""
    return {key: value.float() for key, value in load_file(Path(work) / "orig-rot.safetensors").items()}


class Emulator:
    def __init__(self, base):
        from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM
        from transformers.initialization import no_init_weights

        self.tokenizer = AutoTokenizer.from_pretrained(base)
        config = AutoConfig.from_pretrained(base).text_config
        config.tie_word_embeddings = False
        config._attn_implementation = "sdpa"
        with no_init_weights():
            self.model = Qwen3_5ForCausalLM(config)
        self.model = self.model.float().to(DEVICE).eval()
        self.plain, self.npu = npu_tensors(base)
        self.linears = {name.replace("model.layers", "model.language_model.layers"): module
                        for name, module in self.model.named_modules() if isinstance(module, torch.nn.Linear)}
        assert set(self.linears) == set(self.npu), set(self.linears) ^ set(self.npu)

        parameters = dict(self.model.named_parameters())
        loaded = set()
        for key, value in self.plain.items():
            key = key.replace("model.language_model", "model")
            parameters[key].data.copy_(value.float())
            loaded.add(key)
        linear_weights = {name.replace("model.language_model.layers", "model.layers") + ".weight"
                          for name in self.linears}
        missing = set(parameters) - loaded - linear_weights
        assert not missing, missing

        self.a8 = False
        for module in self.linears.values():
            module.register_forward_pre_hook(self._round_activations)

    def _round_activations(self, module, inputs):
        if not self.a8:
            return None
        x = inputs[0]
        step = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
        return (torch.round(x / step) * step,) + inputs[1:]

    def npu_weight(self, name):
        codes, scale, _ = self.npu[name]
        return codes.to(DEVICE).float() * scale.to(DEVICE)

    def use(self, originals=None):
        """Install all NPU weights, or all original weights if given."""
        for name, module in self.linears.items():
            weight = originals[name].to(DEVICE) if originals is not None else self.npu_weight(name)
            module.weight.data.copy_(weight)

    def load_set(self, path=None):
        """Install one set of 4-bit weights (NAME.q, NAME.s). The 8-bit matrices stay those of the NPU."""
        self.use()
        if path is None:
            return
        tensors = load_file(path)
        for name, module in self.linears.items():
            if name + ".q" in tensors:
                codes, scale = tensors[name + ".q"], tensors[name + ".s"]
                module.weight.data.copy_(codes.to(DEVICE).float() * scale.to(DEVICE))

    def prompt(self, messages, tools=None):
        return self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                                  enable_thinking=False, tokenize=True, return_dict=False)

    def token_id(self, token):
        return self.tokenizer.convert_tokens_to_ids(token)
