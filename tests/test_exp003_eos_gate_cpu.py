from pathlib import Path
import sys,torch,pytest
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from src.models import exp003_eos_gate as G
from transformers import WhisperConfig, WhisperForConditionalGeneration

def pair(impl="sdpa",lora=True):
    torch.manual_seed(42)
    cfg=WhisperConfig(d_model=32,encoder_layers=2,decoder_layers=2,
      encoder_attention_heads=4,decoder_attention_heads=4,encoder_ffn_dim=64,decoder_ffn_dim=64,
      num_mel_bins=80,max_target_positions=128,max_source_positions=20,
      decoder_start_token_id=61,eos_token_id=60,pad_token_id=60,bos_token_id=60,
      vocab_size=64,suppress_tokens=None,begin_suppress_tokens=None,
      attn_implementation=impl)
    m=WhisperForConditionalGeneration(cfg)
    if lora:
        from src.models.exp003_adapters import inject_variant
        inject_variant(m,"V1")
        for k,p in m.named_parameters():
            if "lora_B" in k: torch.nn.init.normal_(p,std=.01)
    m.requires_grad_(False).eval()
    m.generation_config.suppress_tokens=None
    lex=torch.arange(64)<60
    lex[2]=False
    gate=G.StopGate(lex,d=32,heads=4)
    f=torch.randn(2,80,40)
    return m,gate,f,[6333,3260]

def test_count():
    assert sum(p.numel() for p in G.StopGate(torch.arange(51864)<50257).parameters())==149120

def test_entropy_padding():
    q,k,v=(torch.randn(3,n,32) for n in [3,10,10])
    samples=[1,961,3200]
    c,H=G.acoustic_features(q,k,v,samples,4)
    assert ((H>=0)&(H<=1.00001)).all() and (H[0]==0).all()
    k[0,1:]=v[0,1:]=1e7
    k[1,4:]=v[1,4:]=1e7
    with torch.autocast("cpu",dtype=torch.bfloat16):
        c2,H2=G.acoustic_features(q,k,v,samples,4)
    assert torch.equal(H,H2) and torch.equal(c,c2) and c2.dtype==torch.float32
    with pytest.raises(ValueError): G.acoustic_features(q,k,v,[0,3000,1201],4)

def test_eager_attention_cross_check():
    m,g,f,n=pair("eager")
    ids=torch.tensor([[61,3,4],[61,5,6]])
    with G.tap(m,n) as t:
        out=m(input_features=f,decoder_input_ids=ids,use_cache=False,output_attentions=True)
        valid=(torch.arange(20)[None,:]<((torch.tensor(n)+319)//320)[:,None])[:,None,None,:]
        a=out.cross_attentions[-1].float().masked_fill(~valid,0)
        a=a/a.sum(-1,keepdim=True)
        v=t.buf["v"].reshape(2,20,4,8).transpose(1,2)
        ctx=(a@v).transpose(1,2).reshape(2,3,32)
        ent=-(a*a.clamp_min(1e-30).log()).sum(-1)/valid.sum(-1).log()
        h,c,H=t.read(False)
        torch.testing.assert_close(c,ctx,atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(H,ent.transpose(1,2),atol=2e-6,rtol=1e-5)

@pytest.mark.parametrize("impl",["eager","sdpa"])
def test_cache_full_and_gate(impl):
    m,g,f,n=pair(impl)
    ids=torch.tensor([[61,4,2,8],[61,6,9,5]])
    with G.tap(m,n) as t:
        full=m(input_features=f,decoder_input_ids=ids,use_cache=False).logits
        feats=t.read(False)
        assert torch.equal(g(*feats),torch.zeros(2,4))
    torch.nn.init.normal_(g.cond.weight,std=0.03)
    with G.tap(m,n) as t:
        cache=None
        enc=m.model.encoder(f,return_dict=True)
        for i in range(4):
            out=m(encoder_outputs=enc,decoder_input_ids=ids[:,i:i+1],past_key_values=cache,use_cache=True)
            cache=out.past_key_values
            one=t.read(True)
            ref=tuple(x[:,i:i+1] for x in feats)
            for x,y in zip(one,ref): torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(g(*one),g(*ref),atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(out.logits,full[:,i:i+1],atol=1e-5,rtol=1e-5)
        assert t.calls==dict(k=1,v=1,q=4,h=4)
    tr={}
    a=G.generate(m,g,f,n,max_new_tokens=6,trace=tr)
    b=G.generate(m,g,f,n,max_new_tokens=6,use_cache=False)
    assert torch.equal(a,b) and tr["q"]>1 and tr["k"]==tr["v"]==1
    assert not m.proj_out._forward_hooks

def test_supervision_and_cleanup():
    m,g,f,n=pair()
    y=torch.tensor([[5,6,60],[9,60,-100]])
    opt=torch.optim.AdamW(g.parameters(),lr=1e-4)
    ref=m.generate(f,num_beams=1,do_sample=False,max_new_tokens=5,return_timestamps=False,use_cache=True)
    assert torch.equal(ref,G.generate(m,g,f,n,max_new_tokens=5))
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        loss=G.training_loss(m,g,f,n,y)
        loss.backward()
        assert g.cond.weight.grad.norm()>0
        if step: assert g.h.weight.grad.norm()>0 and g.out.weight.grad.norm()>0
        assert all(x.grad is None for x in m.parameters())
        opt.step()
    with pytest.raises(ValueError):
        G.training_loss(m,g,f,n,torch.tensor([[60,6,60],[9,60,-100]]))
    with pytest.raises(ValueError):
        G.generate(m,g,f,[0,7])
    assert not m.proj_out._forward_hooks
    assert not m.model.decoder.layers[-1].encoder_attn.k_proj._forward_hooks

def test_stopgate_teacher_matches_cached_prompt_and_supervision(monkeypatch):
    m,g,f,n=pair()
    m.generation_config.forced_decoder_ids=[[1,62]]
    m.generation_config.no_timestamps_token_id=62
    m.generation_config.is_multilingual=False
    labels=torch.tensor([[5,6,60],[9,60,-100]])
    prompt=torch.tensor([[61,62,5,6],[61,62,9,60]])
    with torch.no_grad():
        ref=m(input_features=f,decoder_input_ids=prompt,use_cache=False).logits[:,1:]
    old=G.stop_loss
    def verify(z,d,y,a,e):
        torch.testing.assert_close(z,ref)
        assert a.tolist()==[[False,True,True],[False,True,False]]
        assert d.shape==labels.shape and torch.equal(y,labels)
        return old(z,d,y,a,e)
    monkeypatch.setattr(G,"stop_loss",verify)
    G.training_loss(m,g,f,n,labels).backward()
    assert g.cond.weight.grad.norm()>0
    G.generate(m,g,f,n,max_new_tokens=4,use_cache=True)

def test_prefix_never_gets_bonus():
    m,g,f,n=pair()
    torch.nn.init.normal_(g.cond.weight,std=.3)
    ids=torch.tensor([[61,2],[61,7]])
    with G.tap(m,n) as t:
        p=G._Processor(t,g,60)
        def step(prefix):
            z=m(input_features=f,decoder_input_ids=prefix,use_cache=False).logits[:,-1,:]
            return z,p(prefix,z)
        a,b=step(ids[:,:1])
        assert torch.equal(a,b)
        a,b=step(ids)
        assert torch.equal(a[0],b[0]) and torch.equal(a[:,:60],b[:,:60])
        assert a[1,60]!=b[1,60] and torch.equal(a[:,61:],b[:,61:])


def test_null_intervention_and_matched_permutation():
    m,g,f,n=pair()
    torch.nn.init.normal_(g.cond.weight,std=.1)
    ref=m.generate(f,num_beams=1,do_sample=False,max_new_tokens=5,return_timestamps=False,use_cache=True)
    assert torch.equal(ref,G.generate(m,g,f,n,max_new_tokens=5,diagnostic="null"))
    G.generate(m,g,f,n,max_new_tokens=5,diagnostic="no_entropy")
    G.generate(m,g,f,n,max_new_tokens=5,diagnostic=("permute",[1,0]))
    G.generate(m,g,f,n,max_new_tokens=5,diagnostic=("constant",4.))
    with pytest.raises(ValueError): G.generate(m,g,f,n,diagnostic=("permute",[0,1]))
    assert not m.proj_out._forward_hooks
