"""Offline development adapter. Exact Chat Completions payload, in-process frozen Qwen3 model."""
import os,sys,json as js
from types import SimpleNamespace
from pathlib import Path
import torch,requests
import run, config
from transformers import AutoModelForCausalLM, AutoTokenizer

model = None
cpu_weights = None
planner_dir = os.environ['LOCAL_PLANNER_DIR']
@torch.inference_mode()
def local_request(url, json, **kwargs):
    global model,cpu_weights,tokenizer
    assert url=='http://127.0.0.1:12349/v1/chat/completions' and json['model']=='Qwen3-4B-local-bf16'
    dev=torch.device(config.DEVICE)
    with torch.random.fork_rng(devices=[0]):
        if model is None:
            tokenizer=AutoTokenizer.from_pretrained(planner_dir,local_files_only=True)
            model=AutoModelForCausalLM.from_pretrained(planner_dir,local_files_only=True,
                                dtype=torch.bfloat16,attn_implementation='sdpa',use_safetensors=True).eval()
            model.requires_grad_(False)
            cpu_weights=model.state_dict()
        prompt=tokenizer.apply_chat_template(json['messages'],tokenize=False,add_generation_prompt=True,
                                            **json.get('chat_template_kwargs',{}))
        tokens=tokenizer(prompt,return_tensors='pt',add_special_tokens=False).to(dev)
        torch.cuda.empty_cache()
        try:
            model.to(dev)
            t=json.get('temperature',0.)
            opts=dict(temperature=t,do_sample=True) if t>0 else dict(do_sample=False)
            ids=model.generate(**tokens, max_new_tokens=json['max_tokens'],use_cache=True,
                               pad_token_id=tokenizer.pad_token_id,**opts)
            n=tokens['input_ids'].shape[1]
            reply=tokenizer.decode(ids[0,n:],skip_special_tokens=True).strip()
            print('Qwen3-4B',n,reply[:200].replace('\n',' '),flush=True)
            response={'model':json['model'],'choices':[{'message':{'content':reply}}],
                      'usage':{'prompt_tokens':n,'completion_tokens':int(ids.shape[1]-n)}}
        finally:
            model.load_state_dict(cpu_weights,assign=True,strict=True)
            for bufmod in model.modules():
                for key,buf in bufmod.named_buffers(recurse=False):
                    if buf.is_cuda:setattr(bufmod,key,buf.cpu())
            torch.cuda.empty_cache()
    return SimpleNamespace(status_code=200,json=lambda:response)
if __name__=='__main__':
    assert config.PRESET=='paper' and config.EXPERIMENT=='E3' and config.TASK in ('suzuki','hplc','xgboost','svm')
    os.environ['PLANNER_BASE_URL']='http://127.0.0.1:12349/v1'
    os.environ['PLANNER_MODEL']='Qwen3-4B-local-bf16'
    requests.post=local_request
    print("Local BF16 Qwen3-4B in process, no remote API. Independent Qwen2.5-7B Actor/Critic.",flush=True)
    run.main()
