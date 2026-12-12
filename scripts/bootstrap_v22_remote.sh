#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/deeplearning_hm
runtime_python=/root/miniconda3/envs/myconda/bin/python
mkdir -p .runtime
"$runtime_python" -m venv --system-site-packages .venv-study
.venv-study/bin/python -m pip install --index-url https://pypi.org/simple 'transformers==4.57.1' 'huggingface-hub>=0.34,<1' 'datasets==3.6.0' 'openai>=2,<3' 'pytest>=8,<9'
.venv-study/bin/python - <<'PY'
from pathlib import Path
import json, hashlib, importlib.metadata, time
import torch
from huggingface_hub import snapshot_download
root=Path('/home/ubuntu/deeplearning_hm')
status=root/'.runtime/v22-environment.json'
versions={m:importlib.metadata.version(m) for m in ['torch','transformers','datasets','openai','pytest','huggingface-hub']}
status.write_text(json.dumps({'versions':versions,'torch_cuda':torch.version.cuda,'time':time.time(),'status':'downloading_model'},indent=2))
path=snapshot_download('Qwen/Qwen2.5-7B-Instruct',revision='a09a35458c702b33eeacc393d103063234e8bc28',local_dir=str(root/'.runtime/models/Qwen2.5-7B-Instruct'),allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
config=json.loads((Path(path)/'config.json').read_text())
assert config['model_type']=='qwen2'
weights={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(path).glob('*.safetensors')}
assert len(weights)==4
# Compare against independently preserved upstream LFS hashes from the old audit.
expected={'model-00001-of-00004.safetensors':'a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7','model-00002-of-00004.safetensors':'f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185','model-00003-of-00004.safetensors':'8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5','model-00004-of-00004.safetensors':'1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd'}
assert weights==expected,'Weight hashes differ from old official model verification'
a=torch.ones((64,64),device='cuda',dtype=torch.float16)
assert (a@a).dtype==torch.float16
torch.cuda.synchronize()
status.write_text(json.dumps({'versions':versions,'torch_cuda':torch.version.cuda,'time':time.time(),'status':'weights_verified_fp16_matmul_passed','model_path':path,'weight_hashes':weights,'note':'Not a model inference or batch entropy equivalence acceptance'},indent=2))
print('Weights verified and FP16 matrix multiplication passed; inference acceptance still required.',flush=True)
PY
