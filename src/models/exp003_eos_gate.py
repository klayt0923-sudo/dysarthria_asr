"""Frozen Whisper + valid-frame conditional EOS residual for *single-segment* greedy ASR.

Use one model per worker. Create the tap anew for each generate/teacher call.
If W* needs v2_forward, keep its existing context around training_loss()/generate().
Attach after all W* module replacements. The gate is a separate fp32 nn.Module.
"""
from contextlib import contextmanager
import threading, weakref
import torch
from torch import nn
from torch.nn import functional as F
from transformers import LogitsProcessor, LogitsProcessorList

def lexical_ids(tok, vocab_size):
    """Build once on CPU. A space, punctuation or forced prompt is not a word."""
    from src.eval.dsr_metrics import dsr_normalize
    special=set(tok.all_special_ids)
    return torch.tensor([
        i < tok.eos_token_id and i not in special and bool(dsr_normalize(
            tok.decode([i],skip_special_tokens=True,clean_up_tokenization_spaces=False)))
        for i in range(vocab_size)],dtype=torch.bool)

class StopGate(nn.Module):
    def __init__(self,lexical,d=768,heads=12,width=64):
        super().__init__()
        self.h=nn.Linear(d,width)
        self.cond=nn.Linear(d+heads,2*width,bias=False)
        self.out=nn.Linear(width,1,bias=False)
        nn.init.zeros_(self.cond.weight)
        self.register_buffer("lexical",torch.as_tensor(lexical,dtype=torch.bool).clone())
        self.width=width
    def forward(self,h,c,entropy):
        # Only the conditioner is zero-initialized. Zeroing out as well would
        # prevent any gradient from reaching this centered residual.
        with torch.autocast(h.device.type,enabled=False):
            x=F.layer_norm(self.h(h.detach().float()),(self.width,))
            a=F.layer_norm(c.detach().float(),(c.shape[-1],))
            gain,bias=self.cond(torch.cat((a,entropy.detach().float()),-1)).chunk(2,-1)
            residual=F.silu(x*(1+gain)+bias)-F.silu(x)
            return 6.*torch.tanh(self.out(residual).squeeze(-1))

def acoustic_features(q,k,v,samples,heads):
    """Q/K/V are POST projection, before Whisper's scale. Output [B,T,D],[B,T,H].
    Renormalize over true frames for the side channel only. Leave base attention intact.
    """
    b,t,d=q.shape
    if k.shape!=v.shape or k.size(0)!=b or k.size(-1)!=d or d%heads:
        raise RuntimeError("cross attention or batch shape changed")
    s=k.size(1)
    n=torch.as_tensor(samples,dtype=torch.long,device=q.device)
    if n.shape!=(b,) or bool(((n<1)|(n>320*s)).any()):
        raise ValueError("expected true 16 kHz sample counts for a single segment")
    length=(n+319)//320
    bad=(torch.arange(s,device=q.device)[None,:]>=length[:,None])[:,None,None,:]
    def split(x):
        return x.detach().float().reshape(b,-1,heads,d//heads).transpose(1,2)
    with torch.autocast(q.device.type,enabled=False):
        q,k,v=map(split,(q,k,v))
        z=(q*((d//heads)**-0.5)) @ k.transpose(-2,-1)
        p=z.masked_fill(bad,-torch.inf).softmax(-1)
        entropy=-(p*p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1)
        entropy=entropy/length.clamp_min(2).float().log()[:,None,None]
        c=(p @ v.masked_fill(bad.transpose(-1,-2),0.)).transpose(1,2).reshape(b,t,d)
        return c,entropy.transpose(1,2)

def _gate_prompt(model):
    # English, single segment, return_timestamps=False. Never double-add a
    # no-timestamps token that is also listed in forced_decoder_ids.
    cfg=model.generation_config
    start=int(model.config.decoder_start_token_id)
    nt=getattr(cfg,"no_timestamps_token_id",None)
    if nt is None:
        forced=getattr(cfg,"forced_decoder_ids",None) or getattr(model.config,"forced_decoder_ids",None)
        if forced and len(forced)==1 and forced[0][0]==1:
            nt=forced[0][1]
    return (start,) if nt is None else (start,int(nt))

_locks=weakref.WeakKeyDictionary()
_guard=threading.Lock()
class _Tap:
    def __init__(self,model,samples):
        self.samples=samples
        self.prompt=_gate_prompt(model)
        self.cross=model.model.decoder.layers[-1].encoder_attn
        self.heads=self.cross.num_heads
        self.handles=[]
        self.buf={}
        self.calls=dict(q=0,k=0,v=0,h=0)
        self.reads=0
    def install(self,model):
        def capture(key):
            def hook(_mod,inputs,outputs):
                x=inputs[0] if key=="h" else outputs
                self.buf[key]=x.detach()
                self.calls[key]+=1
            return hook
        for key in ("q","k","v"):
            self.handles.append(getattr(self.cross,key+"_proj").register_forward_hook(capture(key)))
        self.handles.append(model.proj_out.register_forward_hook(capture("h")))
    def read(self,last):
        if (set(self.buf)!={"q","k","v","h"} or self.calls["q"]!=self.reads+1
                or self.calls["h"]!=self.calls["q"] or self.calls["k"]!=self.calls["v"]):
            raise RuntimeError("stale or bypassed Q/K/V/head. Check W* projection wrappers")
        self.reads+=1
        h,q=self.buf.pop("h"),self.buf.pop("q")
        if last: h,q=h[:,-1:],q[:,-1:]
        if h.shape!=q.shape: raise RuntimeError("decoder position mismatch")
        c,e=acoustic_features(q,self.buf["k"],self.buf["v"],self.samples,self.heads)
        return h,c,e

@contextmanager
def tap(model,samples):
    if model.training: raise ValueError("freeze W* and put it in eval mode")
    with _guard: lock=_locks.setdefault(model,threading.Lock())
    if not lock.acquire(blocking=False): raise RuntimeError("one active batch per model")
    try:
        t=_Tap(model,samples)
        try:
            t.install(model)
            yield t
        finally:
            for handle in t.handles: handle.remove()
            t.buf.clear()
    finally:
        lock.release()

def _check(model,gate,features):
    c=model.config
    e=int(c.eos_token_id)
    if (gate.lexical.shape!=(c.vocab_size,) or gate.lexical.device!=features.device
            or gate.h.weight.dtype!=torch.float32 or gate.lexical[e]
            or gate.lexical[c.decoder_start_token_id]):
        raise ValueError("check English tokenizer, lexical mask, device and fp32 gate")
    if features.shape[-1]!=2*c.max_source_positions:
        raise ValueError("requires one padded Whisper window")
    return e

def stop_loss(base_logits,delta,labels,active,eos):
    """Return per-batch loss, EOS-vs-rest and top-1 margins both use frozen logits."""
    with torch.autocast(delta.device.type,enabled=False):
        z=base_logits.detach().float()
        other=z.clone()
        other[...,eos]=-torch.inf
        m=z[...,eos]-other.logsumexp(-1)+delta
        gap=z[...,eos]-other.amax(-1)+delta
        pos=active & labels.eq(eos)
        neg=active & labels.ne(eos) & labels.ne(-100)
        if not bool(pos.sum(-1).eq(1).all()): raise ValueError("missing supervised EOT")
        # Per-utterance averaging avoids overweighting multi-piece words.
        def avg(vals,mask):
            return vals.masked_fill(~mask,0).sum(-1)/mask.sum(-1).clamp_min(1)
        loss=(avg(F.softplus(-m),pos)
              +2.*avg(F.softplus(m)+.25*F.relu(gap+1.).square(),neg)
              +.01*avg((delta/6.).square(),pos|neg)).mean()
        if not torch.isfinite(loss): raise FloatingPointError("EOS loss")
        return loss

def training_loss(model,gate,features,samples,labels):
    """Use only train split. Labels [text token IDs, EOT, -100...] without BOS.
    Set W*.requires_grad_(False).eval() first. Never update W* in this step.
    """
    eos=_check(model,gate,features)
    if labels.device!=features.device or labels.ndim!=2 or labels.size(0)!=len(samples):
        raise ValueError("label shape/device mismatch")
    valid=labels.ne(-100)
    lengths=valid.sum(-1)
    last=lengths-1
    if (not bool((lengths>=2).all()) or not bool(labels.eq(eos).sum(-1).eq(1).all())
            or not bool(labels.gather(1,last[:,None]).eq(eos).all())
            or not torch.equal(valid,torch.arange(labels.size(1),device=labels.device)[None,:]<lengths[:,None])):
        raise ValueError("require exactly one EOT and right -100 padding")
    if not bool(((labels[valid]>=0)&(labels[valid]<=eos)).all()):
        raise ValueError("no prompt, timestamp or special tokens in reference")
    prompt=labels.new_tensor(_gate_prompt(model)).expand(labels.size(0),-1)
    prev=labels[:,:-1].masked_fill(labels[:,:-1]==-100,model.config.pad_token_id)
    ids=torch.cat((prompt,prev),dim=1)
    # The final prompt token predicts label 0. Prompt positions are never targets.
    offset=prompt.size(1)-1
    active=(gate.lexical[ids[:,offset:]].int().cumsum(-1)>0)&valid
    # no_grad instead of inference_mode: the gate still backpropagates through its own layers.
    with torch.no_grad(),tap(model,samples) as t:
        z=model(input_features=features,decoder_input_ids=ids,use_cache=False,return_dict=True).logits
        h,c,H=t.read(last=False)
    delta=gate(h[:,offset:],c[:,offset:],H[:,offset:])
    return stop_loss(z[:,offset:],delta,labels,active,eos)

class _Processor(LogitsProcessor):
    def __init__(self,t,gate,eos,diagnostic=None):
        self.t,self.gate,self.eos=t,gate,eos
        self.diagnostic=diagnostic
        self.prefix=None
    def __call__(self,input_ids,scores):
        h,c,H=self.t.read(last=True)
        if self.prefix is None:
            self.prefix=input_ids.size(1)
            if not torch.equal(input_ids,input_ids.new_tensor(self.t.prompt).expand(len(input_ids),-1)):
                raise ValueError("StopGate training and generation prompts differ")
            if self.gate.lexical[input_ids].any():
                raise ValueError("unexpected lexical prompt")
        if input_ids.shape!=(scores.size(0),self.prefix+self.t.reads-1) or scores.size(0)!=len(self.t.samples):
            raise RuntimeError("only single-segment greedy decoding, no batch changes")
        seen=self.gate.lexical[input_ids[:,self.prefix:]].any(-1)
        # Diagnostics are evaluation-only. For the permutation, pass a derangement
        # of the batch matched by duration. Do not shuffle tokens, hidden states,
        # reference labels or the recognizer's actual attention.
        if self.diagnostic is None:
            delta=self.gate(h,c,H)[:,0]
        elif self.diagnostic=="null":
            delta=self.gate(h,torch.zeros_like(c),torch.zeros_like(H))[:,0]
        elif self.diagnostic=="no_entropy":
            delta=self.gate(h,c,torch.zeros_like(H))[:,0]
        elif isinstance(self.diagnostic,tuple) and self.diagnostic[0]=="permute":
            ix=torch.as_tensor(self.diagnostic[1],device=c.device,dtype=torch.long)
            idx=torch.arange(len(c),device=c.device)
            if not torch.equal(ix.sort().values,idx) or (ix==idx).any():
                raise ValueError("a matched derangement is required")
            delta=self.gate(h,c[ix],H[ix])[:,0]
        elif isinstance(self.diagnostic,tuple) and self.diagnostic[0]=="constant":
            delta=scores.new_full((len(scores),),float(self.diagnostic[1]))
        else:
            raise ValueError("unknown diagnostic")

        if not bool(torch.isfinite(delta).all()): raise FloatingPointError("nonfinite EOS gate")
        y=scores.clone()
        old=scores[:,self.eos]
        # Do not override the built-in suppression of EOS or mutate the caller's scores.
        y[:,self.eos]=torch.where(seen & torch.isfinite(old),old+delta.to(old.dtype),old)
        return y

@torch.no_grad()
def generate(model,gate,features,samples,*,max_new_tokens=64,use_cache=True,trace=None,diagnostic=None):
    """Fresh Q/K/V capture for every independent batch. No extra EOS bias."""
    eos=_check(model,gate,features)
    if model.generation_config.eos_token_id!=eos:
        raise ValueError("generation EOT mismatch")
    with tap(model,samples) as t:
        proc=_Processor(t,gate,eos,diagnostic)
        y=model.generate(input_features=features,num_beams=1,do_sample=False,
                         num_return_sequences=1,return_timestamps=False,
                         max_new_tokens=max_new_tokens,use_cache=use_cache,
                         logits_processor=LogitsProcessorList([proc]))
        if t.reads==0 or t.calls["q"]!=t.reads: raise RuntimeError("missing EOS step")
        if trace is not None: trace.update(t.calls,reads=t.reads)
        return y

