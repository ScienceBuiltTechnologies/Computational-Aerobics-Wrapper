"""Frozen forward-only adapters. No training, generation, or remote model downloads."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import numpy as np
from .mathops import finite_vector, digest_array, ETA
from .tasks import Task, LABELS, rng_for
from .basis import check_subspace, BasisIntervention
from .integrity import HookManager

@dataclass(frozen=True)
class Observation:
    before: np.ndarray
    after: np.ndarray
    logits: np.ndarray
    token_count: int | None
    intervention_applied: bool

class ToyAdapter:
    """Manually constructed frozen sparse MLP for wrapper validation only.
    Fixed rule units map residue pairs to output classes, with near-tie alternatives.
    No optimizer, learnt weights, or LLM semantics. Not evidence of LLM benefit.
    """
    name = "synthetic-frozen-mlp"
    def __init__(self):
        r = rng_for(1027, "fixture")
        # op (3), a residue (5), b residue (5), absent flag (1), magnitude (2)
        self.w1 = np.zeros((88,16), dtype=np.float64)
        self.b1 = np.full(88,-2., dtype=np.float64)
        self.w2 = r.normal(0,.1,(6,88))
        self.b2 = np.zeros(6,dtype=np.float64)
        j=0
        for op in range(3):
            for a in range(5):
                for b in range(5):
                    self.w1[j,[op,3+a,8+b]]=1
                    target=(a+b if op==0 else a-b if op==1 else a*b)%5
                    self.w2[:,j]=-0.4
                    self.w2[target,j]=1.5
                    self.w2[(target+1)%5,j]=1.48 if j%5==0 else .25
                    j+=1
        # Missing-operand channel and weak unrelated auxiliary directions.
        self.w1[75,13]=3.; self.b1[75]=-2.
        self.w2[:,75]=-.5; self.w2[5,75]=1.7
        self.w1[76:]=r.normal(0,.3,(12,16))
        self.b1[76:]=r.uniform(-.8,-.15,12)
        self.w2[:,76:]=r.normal(0,.08,(6,12))
        for array in self.arrays(): array.setflags(write=False)
    def arrays(self): return (self.w1,self.b1,self.w2,self.b2)
    def fingerprint(self):
        return hashlib.sha256("".join(digest_array(a) for a in self.arrays()).encode()).hexdigest()
    def identity(self):
        return {"adapter": self.name,"checkpoint": self.fingerprint(),"dtype":"float64",
                "layer":"hidden.relu","width":88,"parameters":sum(a.size for a in self.arrays()),
                "fixture":"hand-constructed rule network; not trained; not an LLM"}
    def infer(self,task: Task,intervention=None):
        x=np.zeros(16)
        x[("sum","diff","product").index(task.op)]=1
        x[3+task.a%5]=1
        if task.b is None: x[13]=1
        else: x[8+task.b%5]=1
        x[14]=np.tanh(task.a/10000); x[15]=np.tanh((task.b or 0)/10000)
        before=finite_vector(np.maximum(self.w1@x+self.b1,0))
        after=intervention.apply(before) if intervention else before.copy()
        return Observation(before,after,finite_vector(self.w2@after+self.b2,6),None,intervention is not None)

class HFAdapter:
    """Optional local-only Hugging Face causal-LM, single final-token block hook.

    Requires a trusted local safetensors checkpoint, PyTorch and Transformers.
    No remote code, downloads, auto model search, or persistent caches.
    """
    name="local-hf-causal-lm"
    def __init__(self,cfg):
        # Do not allow auto-download even when libraries were configured online.
        os.environ["HF_HUB_OFFLINE"]="1"; os.environ["TRANSFORMERS_OFFLINE"]="1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"; os.environ["HF_DATASETS_OFFLINE"]="1"
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("optional HF adapter requires installed torch, transformers, and safetensors; see README") from exc
        self.torch=torch; self.cfg=cfg
        self.root=Path(cfg.model_dir).resolve(strict=True)
        if not self.root.is_dir() or not list(self.root.glob("*.safetensors")):
            raise ValueError("local checkpoint directory must contain safetensors weight files")
        if cfg.device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA is not available")
        torch.manual_seed(cfg.seed)
        torch.use_deterministic_algorithms(True)
        if cfg.device=="cuda":
            torch.backends.cuda.matmul.allow_tf32=False
        self.tokenizer=AutoTokenizer.from_pretrained(str(self.root),local_files_only=True,trust_remote_code=False)
        dtype={"float32":torch.float32,"float16":torch.float16,"bfloat16":torch.bfloat16}[cfg.dtype]
        self.model=AutoModelForCausalLM.from_pretrained(str(self.root),local_files_only=True,
                    trust_remote_code=False,use_safetensors=True,torch_dtype=dtype,
                    attn_implementation="eager").to(cfg.device).eval()
        self.model.requires_grad_(False)
        self.layer=self.model.get_submodule(cfg.layer_path)
        self._hooks=HookManager(self.layer)
        self._weight_id=self.fingerprint()
        self._tokenizer_hash=self._hash_tokenizer()
    def _hash_tokenizer(self):
        names=("tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt","tokenizer.model","spiece.model","config.json")
        h=hashlib.sha256()
        for name in names:
            p=self.root/name
            if p.is_file():
                h.update(name.encode())
                with p.open("rb") as f:
                    for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
        return h.hexdigest()
    def fingerprint(self):
        # Keep exact registered parameter/buffer hashes, including nonpersistent
        # named buffers omitted by state_dict. No inference can overlap hashing.
        with self._hooks.guard():
            h=hashlib.sha256()
            for category, named in (("state_dict",self.model.state_dict().items()),("named_buffers",self.model.named_buffers())):
                h.update(category.encode())
                for name,t in named:
                    h.update(name.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
                    v=t.detach().contiguous().reshape(-1)
                    for i in range(0,v.numel(),1_000_000):
                        h.update(v[i:i+1_000_000].cpu().contiguous().view(self.torch.uint8).numpy().tobytes())
            return h.hexdigest()
    def identity(self):
        return {"adapter":self.name,"checkpoint":self._weight_id,"tokenizer_config_hash":self._tokenizer_hash,
                "architecture":type(self.model).__name__,"checkpoint_name":self.root.name,
                "layer":self.cfg.layer_path,"dtype":self.cfg.dtype,"device":self.cfg.device,
                "torch_version":self.torch.__version__,"parameters":sum(p.numel() for p in self.model.parameters()),
                "scoring":"conditional next-token probability restricted to six options; not free generation"}
    def infer(self,task,intervention=None):
        with self._hooks.guard():
            return self._infer_guarded(task,intervention)

    def _infer_guarded(self,task,intervention):
        torch=self.torch
        prompt=task.prompt()
        base=self.tokenizer.encode(prompt,add_special_tokens=False)
        if not base or len(base)>512: raise ValueError("probe token budget exceeded")
        ids=[]
        for label in LABELS:
            encoded=self.tokenizer.encode(prompt+" "+label,add_special_tokens=False)
            if encoded[:-1]!=base or len(encoded)!=len(base)+1:
                raise ValueError("option is not one context-stable token for this tokenizer; adapter cannot score safely")
            ids.append(encoded[-1])
        if len(set(ids))!=6: raise ValueError("option token collision")
        observed=[]
        def hook(_module,_inputs,output):
            if observed: raise RuntimeError("selected layer invoked more than once")
            tensor=output[0] if isinstance(output,tuple) else output
            if not torch.is_tensor(tensor) or tensor.ndim!=3 or tensor.shape[0]!=1:
                raise RuntimeError("selected layer must return a hidden-state tensor or tensor-first tuple [1,T,D]")
            before=finite_vector(tensor[0,-1].detach().float().cpu().numpy())
            proposed=intervention.apply(before) if intervention else before.copy()
            if intervention is None:
                after=before.copy(); observed.append((before,after)); return None
            new=tensor.clone()
            limit=intervention.alpha*max(float(np.linalg.norm(before)),ETA)
            # Quantizing back to a model dtype can increase the mathematical norm.
            # Deterministically back off the proposal, then check realized delta.
            raw=proposed-before
            factor=1.
            for _ in range(5):
                new[0,-1]=torch.as_tensor(before+factor*raw,device=tensor.device,dtype=tensor.dtype)
                after=finite_vector(new[0,-1].detach().float().cpu().numpy(),before.size)
                realized=float(np.linalg.norm(after-before))
                if realized<=limit+1e-9:break
                factor*=min(.99,.99*limit/realized)
            else:raise RuntimeError("dtype rounding exceeded perturbation norm budget; use float32")
            check_subspace(intervention,after-before,before,float32_rounding=self.cfg.dtype=="float32")
            observed.append((before,after))
            return (new,*output[1:]) if isinstance(output,tuple) else new
        with self._hooks.temporary(hook):
            with torch.inference_mode():
                input_ids=torch.tensor([base],device=self.cfg.device,dtype=torch.long)
                out=self.model(input_ids=input_ids,use_cache=False,return_dict=True)
                logits=finite_vector(out.logits[0,-1,ids].detach().float().cpu().numpy(),6)
            if len(observed)!=1: raise RuntimeError("selected layer did not fire")
            return Observation(observed[0][0],observed[0][1],logits,len(base),intervention is not None)
