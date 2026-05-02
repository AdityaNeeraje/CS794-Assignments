"""
Sample from a trained model
"""
import os
import pickle
from contextlib import nullcontext
import torch
import tiktoken
from model import GPTConfig, GPT
from trie import Trie

# -----------------------------------------------------------------------------
init_from = 'resume' # either 'resume' (from an out_dir) or a gpt2 variant (e.g. 'gpt2-xl')
out_dir = 'out' # ignored if init_from is not 'resume'
start = "\n" # or "<|endoftext|>" or etc. Can also specify a file, use as: "FILE:prompt.txt"
num_samples = 10 # number of samples to draw
max_new_tokens = 500 # number of tokens generated in each sample
temperature = 0.8 # 1.0 = no change, < 1.0 = less random, > 1.0 = more random, in predictions
drop_early_indices = False
top_k = 200 # retain only the top_k most likely tokens, clamp others to have 0 probability
seed = 1337
device = 'cuda' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1', etc.
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32' or 'bfloat16' or 'float16'
compile = False # use PyTorch 2.0 to compile the model to be faster
exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# model
if init_from == 'resume':
    # init from a model saved in a specific directory
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
elif init_from.startswith('gpt2'):
    # init from a given GPT-2 model
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))

model.eval()
model.to(device)
if compile:
    model = torch.compile(model) # requires PyTorch 2.0 (optional)

# look for the meta pickle in case it is available in the dataset folder
load_meta = False
if init_from == 'resume' and 'config' in checkpoint and 'dataset' in checkpoint['config']: # older checkpoints might not have these...
    meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl')
    load_meta = os.path.exists(meta_path)
if load_meta:
    print(f"Loading meta from {meta_path}...")
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    # TODO want to make this more general to arbitrary encoder/decoder schemes
    stoi, itos = meta['stoi'], meta['itos']
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])
else:
    # ok let's assume gpt-2 encodings by default
    print("No meta.pkl found, assuming GPT-2 encodings...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)

# encode the beginning of the prompt
with open(start, 'r', encoding='utf-8') as f:
    start_list = f.readlines()
start_ids = [encode(start) for start in start_list]
# x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

tr = Trie()
for i, start_id in enumerate(start_ids):
    tr.insert(start_id, i+1)
tr.compress()

answer = [None]*len(start_ids)
k_cache = None
v_cache = None
def generate_from_node(model, node, prefix_so_far):
    global k_cache, v_cache, answer
    assert k_cache is None or (k_cache[0].size(2)==len(prefix_so_far))
    with torch.no_grad():
        with ctx:
            for key, value in node.children.items():
                start_id = torch.tensor(list(key), dtype=torch.long, device=device)[None, ...]
                # print(start_id)
                if value.is_end_of_word != 0:
                    y, k, v = model.generate(start_id, max_new_tokens, temperature=temperature, top_k=top_k, k_cache=k_cache, v_cache=v_cache)
                    if value.is_end_of_word - 1 == 1:
                        with open('output_debug.txt', 'w', encoding='utf-8') as f:
                            f.write(str(k[0][0,0][0:,0]) + '\n')
                            f.write(decode((prefix_so_far + y[0,1:].tolist())) + '\n')
                    # print("HERE", (prefix_so_far + list(key) + y[0,1:].tolist()))
                    answer[value.is_end_of_word - 1] = decode((prefix_so_far + y[0,1:].tolist()))
                    k_cache = [k_cache_block[:,:,:len(prefix_so_far),:] for k_cache_block in k_cache]
                    v_cache = [v_cache_block[:,:,:len(prefix_so_far),:] for v_cache_block in v_cache]
                _, k_cache, v_cache = model.generate(start_id, 1, temperature=temperature, top_k=top_k, k_cache=k_cache, v_cache=v_cache)
                generate_from_node(model, value, prefix_so_far + list(key))
                k_cache = [k_cache_block[:,:,:len(prefix_so_far),:] for k_cache_block in k_cache]
                v_cache = [v_cache_block[:,:,:len(prefix_so_far),:] for v_cache_block in v_cache]
                # node.ks[tuple(key)] = [block_cache[:,:,-len(key):,:] for block_cache in new_k_cache]
                # node.vs[tuple(key)] = [block_cache[:,:,-len(key):,:] for block_cache in new_v_cache]
with open('output_trie.txt', 'w', encoding='utf-8') as f:
    pass
with open('output_normal.txt', 'w', encoding='utf-8') as f:
    pass
generate_from_node(model, tr.root, [])
for ans in answer:
    # print(ans)
    with open('output_trie.txt', 'a', encoding='utf-8') as f:
        f.write(ans + '\n---------------\n')
with open('output_debug2.txt', 'w', encoding='utf-8') as f:
    pass
for start_id in start_ids:
    with torch.no_grad():
        with ctx:
            y, k, v = model.generate(torch.tensor(start_id, dtype=torch.long, device=device)[None, ...], max_new_tokens, temperature=temperature, top_k=top_k)
            # print(decode(y[0].tolist()))
            # print(k)
            with open('output_debug2.txt', 'a', encoding='utf-8') as f:
                f.write(str(k[0][0,0][0:,0]) + '\n')
                f.write(decode(y[0].tolist()) + '\n')
            with open('output_normal.txt', 'a', encoding='utf-8') as f:
                f.write(decode(y[0].tolist()) + '\n---------------\n')
# run generation
# for start_id in start_ids:
#     with torch.no_grad():
#         with ctx:
#             for k in range(num_samples):
#                 y = model.generate(start_id, max_new_tokens, temperature=temperature, top_k=top_k)
#                 print(decode(y[0].tolist()))
#                 print('---------------')
