# M0 (ReAttention, 16-bit cache) at 64K, depths 25 and 50, 30 trials per depth.
# Serves two purposes:
#   1. Reproduction check: trials 0-9 must match job 271582's saved predictions.
#   2. Baseline for the middle-of-document screen (F1, F2, F3 and the T>1 control).
# re_attn_config identical to every July ReAttention run.
from mmengine.config import read_base
from opencompass.runners import LocalRunner
from opencompass.partitioners import NaivePartitioner
from opencompass.tasks import OpenICLInferTask, OpenICLEvalTask
from opencompass.models import ReAttentionCausalLM

import torch

with read_base():
    from opencompass.configs.datasets.needlebench.needlebench.needlebench_single_v2_64k_d25d50_n30 import needlebench_en_datasets

datasets = list(needlebench_en_datasets)

re_attn_config = {
    'global_size': 32, 'mid_size': 4, 'span_size': 32,
    'local_size': 2048, 'chunk_size': 256,
    'first_prefill': 4096, 'recall_type': 'qk',
    'pe_original': False, 'q_cache_len': 0,
    'rope_scaling': None, 'recall_option': 'default',
    'unique_option': 'group_unique',
    'key_compress_ratio': 1, 'value_compress_ratio': 1,
    'recall_clip': 63,
}

models = [
    dict(
        type=ReAttentionCausalLM,
        abbr='llama2_7b-v2-m0-niah64k-d25d50-n30',
        path='/home/rethinkingai-self/24b0400/models/Llama-2-7b-chat-hf',
        model_type='llama',
        tokenizer_path='/home/rethinkingai-self/24b0400/models/Llama-2-7b-chat-hf',
        tokenizer_kwargs=dict(padding_side='left', truncation_side='left',
                              use_fast=False, trust_remote_code=True),
        max_out_len=32,
        batch_size=1,
        model_kwargs=dict(device_map='auto', torch_dtype=torch.bfloat16, trust_remote_code=True),
        re_attn_config=re_attn_config,
        prompt_format='{prompt}',
        batch_padding=False,
        run_cfg=dict(num_gpus=1, num_procs=1),
        chat_enable=False,
        attn_implementation='flash_attention_2',
    )
]

work_dir = './outputs/v2_m0_niah64k_d25d50_n30/'

infer = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(type=LocalRunner, task=dict(type=OpenICLInferTask)),
)

eval = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(type=LocalRunner, max_num_workers=8,
                task=dict(type=OpenICLEvalTask, dump_details=True)),
)
