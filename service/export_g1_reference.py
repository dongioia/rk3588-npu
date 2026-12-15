# SPDX-License-Identifier: MIT
"""Offline teacher forcing on a local Qwen3.5 checkpoint, without remote code."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json
from pathlib import Path
import torch,transformers
from transformers import Qwen3_5ForConditionalGeneration

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def export(model,prompt,targets,out):
    inputs=torch.tensor([prompt+targets[:-1]],dtype=torch.long)
    with torch.inference_mode():
        data=model(input_ids=inputs, use_cache=False, output_hidden_states=True,
                   logits_to_keep=len(targets))
    logits=data.logits[0].float()
    if logits.shape!=(len(targets),model.config.text_config.vocab_size) or not torch.isfinite(logits).all():
        raise ValueError('invalid logits')
    states=torch.stack([x[0,-len(targets):].float() for x in data.hidden_states])
    if not torch.isfinite(states).all():raise ValueError('invalid states')
    for name,value in [('logits.f32le',logits),('states.f32le',states)]:
        with (out/name).open('xb') as f:value.numpy().astype('<f4',copy=False).tofile(f)
    return dict(shape=list(logits.shape),states=list(states.shape),top1=logits.argmax(-1).tolist(),
                logits_sha256=digest(out/'logits.f32le'),states_sha256=digest(out/'states.f32le'))

def main():
    parser=argparse.ArgumentParser()
    for k in ['model','prompt','targets','output']:parser.add_argument(k,type=Path)
    a=parser.parse_args()
    prompt,=json.loads(a.prompt.read_bytes())
    targets=json.loads(a.targets.read_bytes())
    if len(prompt)!=512 or len(targets)!=129 or not all(type(t)==int and 0<=t<248320 for t in prompt+targets):raise ValueError('G1 data')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    model=Qwen3_5ForConditionalGeneration.from_pretrained(a.model,local_files_only=True,
        use_safetensors=True,dtype=torch.float32,attn_implementation='eager').eval()
    if model.config.text_config.vocab_size!=248320 or model.config.text_config.num_hidden_layers!=32:
        raise ValueError('unexpected model')
    a.output.mkdir(mode=0o700)
    report=export(model,prompt,targets,a.output)
    report.update(prompt=digest(a.prompt),targets=digest(a.targets),transformers=transformers.__version__,torch=torch.__version__)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
