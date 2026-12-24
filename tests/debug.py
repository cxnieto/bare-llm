import json,subprocess,sys
from pathlib import Path
import gguf,numpy as np,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
sys.path.insert(0,'tests')
from qwen2 import rename
name='Qwen/Qwen2.5-1.5B-Instruct'
tok=AutoTokenizer.from_pretrained(name);m=AutoModelForCausalLM.from_pretrained(name,dtype=torch.float32).eval()
print({k:v for k,v in m.config.to_dict().items() if 'rope' in k or 'eps' in k or 'slid' in k or 'layer_types'==k and v[0]})
texts=json.loads(Path('tests/texts.json').read_text('utf-8'))
def run(*c):
    r=subprocess.run(c,capture_output=True,encoding='utf-8',check=True);return [l.split() for l in r.stdout.splitlines()]
for path in sys.argv[1:]:
    r=gguf.GGUFReader(path)
    print('=====',path);
    for k,f in r.fields.items():
        if not k.startswith('tokenizer'):print(k,f.contents())
    print('tie/output', [t.name for t in r.tensors if t.name.startswith('output')])
    ts={t.name:t for t in r.tensors};sd=m.state_dict();w=[]
    for n,v in sd.items():
        if n=='lm_head.weight': g='output.weight'
        else: g=rename(n)
        if g not in ts: print('missing',g);continue
        a=gguf.quants.dequantize(ts[g].data,ts[g].tensor_type).astype(np.float32).reshape(v.shape);b=v.numpy()
        w.append((float(np.abs(a-b).max()/(np.abs(b).max())),g,str(ts[g].tensor_type)))
    w.sort(reverse=True);print('worst relative weight differences',w[:4])
    for t in texts:
        ids=tok.encode(t)
        with torch.no_grad():lg=m(torch.tensor([ids])).logits[0].log_softmax(-1)
        s=run('build/bare-llm',path,t,'--score')
        d=[abs(float(x[1])-float(lg[i,ids[i+1]])) for i,x in enumerate(s)]
        print(len(ids),'same',sum(int(x[0])==int(lg[i].argmax()) for i,x in enumerate(s)),'mean %.4f max %.4f'%(np.mean(d),max(d)),'first',[round(x,3) for x in d[:8]])
    ids=tok.encode(texts[2])
