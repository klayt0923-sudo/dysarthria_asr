"""Apply the accompanying patch at ced3939 / 2ca88f8 before running these tests."""
import json
from types import SimpleNamespace
import torch
from torch import nn
import pytest
try:
    import soundfile as sf
except Exception:
    import wave as _wave
    class _SF:
        @staticmethod
        def write(path, data, sr):
            import numpy as _np
            x = _np.clip(_np.asarray(data) * 32767.0, -32768, 32767).astype("<i2")
            with _wave.open(str(path), "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(int(sr))
                wf.writeframes(x.tobytes())
    sf = _SF()
import transformers as hf
from src.train import run_table2a_baselines as T

class Fake(nn.Module):
    _send_mask=True
    def forward(self,input_values,attention_mask=None):
        assert torch.equal(input_values.long(),attention_mask)
        b,l=input_values.shape
        y=torch.zeros(b,l//10,32,dtype=torch.float16)
        y[:,:,0]=1
        y[:,0,7]=3
        if l>20: y[:,2:,24]=2
        return SimpleNamespace(logits=y)
    @property
    def wav2vec2(self):
        return SimpleNamespace(_get_feat_extract_output_lengths=lambda n:n//10)

def test_tails_and_path():
    vocab={i:x for x,i in T.CTC_CHAR_VOCAB.items()}
    x,z=torch.ones(20),torch.ones(40)
    assert T._ctc_greedy_decode(Fake(),[x],vocab,"cpu")==["a"]
    assert T._ctc_greedy_decode(Fake(),[x,z],vocab,"cpu")==["a","ab"]
    with pytest.raises(ValueError,match="path"):
        T._ctc_loss_batch(Fake(),[x],[[7,7]],"cpu")
    assert T._ctc_loss_batch(Fake(),[x],[[7]],"cpu").dtype==torch.float32
    with pytest.raises(ValueError): T.score_rows({},[dict(utt_id="a")])

def test_scaler_micro_replay_and_nan():
    m=nn.Linear(1,1,bias=False)
    m.eval()
    opt=torch.optim.SGD(m.parameters(),lr=1.)
    sc=torch.amp.GradScaler("cpu")
    calls=[]
    with torch.no_grad(): m.weight.fill_(1)
    def loss(ids):
        assert m.training
        calls.append(ids)
        return m.weight.sum()*(1e35 if len(calls)==1 else 1.)
    assert T._update(m,opt,list(m.parameters()),sc,[1,2],1,loss)==1
    assert calls==[[1],[2],[1],[2]]
    calls.clear()
    def bad(ids):
        calls.append(ids)
        return m.weight.sum()*(float("nan") if len(calls)==2 else 1.)
    with pytest.raises(FloatingPointError): T._update(m,opt,list(m.parameters()),sc,[1,2],1,bad)
    assert m.weight.grad is None

def case(path,model_id):
    args=SimpleNamespace(model_dir=str(path),model_id=model_id,fold='fold_05',family='ctc',
        mode='ft',grad_checkpointing=True,seed=42,precision='fp32',max_epochs=2,
        micro_batch=4,grad_accum=4,max_session_seconds=0,head_lr=1e-4,
        backbone_lr=3e-5,patience=4,out_dir=path,hardware="cpu",eos_deltas=(0.,))
    items={"train":[],"val":[]}
    for r,group in items.items():
        for i in range(4):
            uid=r+str(i)
            wav=path/(uid+'.wav')
            sf.write(wav, (torch.randn(6000+i*330)*.1).numpy(),16000)
            group.append(dict(utt_id=uid,speaker=str(i),severity='mild' if i<2 else 'control',
                cohort='dysarthric' if i<2 else 'control', word='a-b' if i==0 else 'a',
                audio_path=str(wav)))
    return args,items

@pytest.mark.parametrize("name,arch,model",[
    ("facebook/wav2vec2-base-960h","Wav2Vec2","Wav2Vec2ForCTC"),
    ("facebook/hubert-base-ls960","Hubert","HubertModel"),
    ("microsoft/wavlm-base-plus","WavLM","WavLMModel")])
def test_local_ctc(tmp_path,name,arch,model):
    torch.manual_seed(42)
    cfg=getattr(hf,arch+'Config')(vocab_size=32,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_conv_pos_embeddings=8,
        num_conv_pos_embedding_groups=2,conv_dim=(8,)*7,mask_time_prob=0.,layerdrop=0.,
        feat_extract_norm='layer' if arch=='WavLM' else 'group')
    getattr(hf,model)(cfg).save_pretrained(tmp_path)
    fe=hf.Wav2Vec2FeatureExtractor(do_normalize=arch!='WavLM',return_attention_mask=arch=='WavLM')
    fe.save_pretrained(tmp_path)
    if arch=='Wav2Vec2':
        (tmp_path/'vocab.json').write_text(json.dumps(T.CTC_CHAR_VOCAB))
        hf.Wav2Vec2CTCTokenizer(str(tmp_path/'vocab.json')).save_pretrained(tmp_path)
    args,items=case(tmp_path,name)
    rep=T.run_ctc(args,items,'cpu')
    assert rep["best_step"]>0 and rep["final_step"]==2
    assert rep["ctc_head"]==("pretrained_reused" if arch=="Wav2Vec2" else "new_char_head")
    assert rep['metrics_by_delta']['0.0']['patient']['n_utterances']==2
    assert rep["overflow_retries"]==0 and rep["send_attention_mask"]==(arch=="WavLM")

def test_whisper_grad_checkpoint(tmp_path,monkeypatch):
    torch.manual_seed(42)
    cfg=hf.WhisperConfig(vocab_size=64,d_model=16,encoder_layers=1,decoder_layers=1,
        encoder_attention_heads=2,decoder_attention_heads=2,encoder_ffn_dim=32,
        decoder_ffn_dim=32,num_mel_bins=80,max_source_positions=20,max_target_positions=128,
        pad_token_id=2,eos_token_id=2,bos_token_id=1,decoder_start_token_id=1,
        suppress_tokens=None,begin_suppress_tokens=None)
    m=hf.WhisperForConditionalGeneration(cfg)
    m.save_pretrained(tmp_path)
    class Tok:
        eos_token_id=2
        def __call__(self,x,**kw):return SimpleNamespace(input_ids=[3,4] if ' ' in x else [3])
        def batch_decode(self,x,**kw):return ['a']*len(x)
    def feats(w,**kw):return SimpleNamespace(input_features=torch.from_numpy(w[:3200]).view(1,80,40))
    monkeypatch.setattr(hf.WhisperProcessor,'from_pretrained',lambda *a,**kw:SimpleNamespace(tokenizer=Tok(),feature_extractor=feats))
    args,items=case(tmp_path,'openai/whisper-medium.en')
    args.family="whisper"
    args.mode="lora"
    rep=T.run_whisper(args,items,'cpu')
    assert rep["best_step"]>0 and rep["final_step"]==2
    ck=torch.load(T.unit_best_path(tmp_path,args.family,args.model_id,args.fold,args.mode),weights_only=True)
    assert any(v.abs().sum()>0 for n,v in ck.items() if 'lora_B' in n)

