"""Mocked training loader contracts; never allocate a model or launch training."""
import importlib.util
import sys
import types
from pathlib import Path
import pytest
from src.config import Config
from src import lfm3_pretrained_guard as guard

class StopAtModelLoad(Exception):
    pass

@pytest.fixture
def stack(monkeypatch):
    seen=[]
    def forbidden(*a,**kw):
        raise AssertionError("unverified load or training reached")
    torch=types.ModuleType("torch")
    torch.bfloat16="bf16"
    tf=types.ModuleType("transformers")
    tf.__path__=[]
    tf.configuration_utils=types.ModuleType("transformers.configuration_utils")
    tf.AutoConfig=object()
    tf.AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=forbidden)
    def tokenize(path,**kw):
        seen.append(("tokenizer",path,kw))
        return types.SimpleNamespace(pad_token="pad",eos_token="eos")
    tf.AutoTokenizer=types.SimpleNamespace(from_pretrained=tokenize)
    peft=types.ModuleType("peft")
    peft.LoraConfig=peft.get_peft_model=peft.prepare_model_for_kbit_training=forbidden
    trl=types.ModuleType("trl")
    trl.SFTTrainer=forbidden
    datasets=types.ModuleType("datasets")
    datasets.Dataset=object()
    for name,obj in [("torch",torch),("transformers",tf),
                     ("transformers.configuration_utils",tf.configuration_utils),
                     ("peft",peft),("trl",trl),("datasets",datasets)]:
        monkeypatch.setitem(sys.modules,name,obj)
    spec=importlib.util.spec_from_file_location("src._train_wiring_fixture",
        Path(__file__).resolve().parents[1]/"src/train.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    def verify(path):
        seen.append(("verify",path))
        return "/synthetic/LFM3-pinned"
    def load(path,config,model,dtype,**kw):
        seen.append(("model",path,config,model,dtype,kw))
        raise StopAtModelLoad
    monkeypatch.setattr(guard,"verify_official_lfm3_snapshot",verify)
    monkeypatch.setattr(guard,"load_pretrained_lfm3",load)
    monkeypatch.setattr(mod,"_load_lfm3_tokenizer",lambda tok,name:tok)
    monkeypatch.delenv("TRAIN_MODEL_NAME",raising=False)
    monkeypatch.delenv("TRAIN_LOAD_4BIT",raising=False)
    return mod,seen,tf

def cfg(**changes):
    return Config(raw={"train":{"model_name":"LiquidAI/LFM3-1.7B",
        "load_in_4bit":False,"load_in_8bit":False,**changes}})

def test_verified_checkpoint_before_tokenizer_and_model(stack):
    mod,seen,tf=stack
    with pytest.raises(StopAtModelLoad):
        mod._train_peft(cfg(),[])
    assert [e[0] for e in seen]==["verify","tokenizer","model"]
    assert seen[1][1]==seen[2][1]=="/synthetic/LFM3-pinned"
    assert seen[1][2]=={"trust_remote_code":True,"local_files_only":True}
    assert seen[2][2:5]==(tf.AutoConfig,tf.AutoModelForCausalLM,"bf16")
    assert seen[2][5]=={"device_map":"auto"}

@pytest.mark.parametrize("flag",["load_in_4bit","load_in_8bit"])
def test_unsupported_quantization_refused_before_loading(stack,flag):
    mod,seen,_=stack
    with pytest.raises(mod.TrainError,match="quantization"):
        mod._train_peft(cfg(**{flag:True}),[])
    assert seen==[]

def test_bad_checkpoint_stops_before_tokenizer(stack,monkeypatch):
    mod,seen,_=stack
    def reject(path):
        raise guard.LFM3CheckpointError("synthetic revision mismatch")
    monkeypatch.setattr(guard,"verify_official_lfm3_snapshot",reject)
    with pytest.raises(mod.TrainError,match="checkpoint verification failed"):
        mod._train_peft(cfg(),[])
    assert seen==[]

def test_bad_loading_report_is_not_training_success(stack,monkeypatch):
    mod,seen,_=stack
    def reject(*a,**kw):
        raise guard.LFM3CheckpointError("lfm3_weight_keys_incomplete")
    monkeypatch.setattr(guard,"load_pretrained_lfm3",reject)
    with pytest.raises(mod.TrainError,match="pretrained loading failed"):
        mod._train_peft(cfg(),[])
    assert [x[0] for x in seen]==["verify","tokenizer"]
