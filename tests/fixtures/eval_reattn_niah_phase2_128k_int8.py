# APPROXIMATION of the July 128K INT8 config (job 272261), built from the 64K fixture; the real file is on Prajna.
from mmengine.config import read_base
from opencompass.runners import LocalRunner
from opencompass.partitioners import NaivePartitioner
from opencompass.tasks import OpenICLInferTask, OpenICLEvalTask
from opencompass.models import ReAttentionCausalLM

import torch

with read_base():
    from opencompass.configs.datasets.needlebench.needlebench.needlebench_phase2_128k import needlebench_origin_en_datasets
    from opencompass.configs.datasets.needlebench.needlebench.needlebench_phase2_summarizer import needlebench_phase2_summarizer as summarizer

datasets = []
datasets += needlebench_origin_en_datasets

# Same re_attn_config already established/approved in eval_reattn_mini.py's
# corrected (attention-scope-fixed) configuration -- current ReAttention
# settings, unchanged, per Phase 2 instruction not to alter chunk_size etc.
# without asking.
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
        abbr='llama2_7b-reattn-niah-phase2-128k-int8',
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

work_dir = './outputs/niah_phase2_128k_int8/'

infer = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(type=LocalRunner, task=dict(type=OpenICLInferTask)),
)

eval = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(
        type=LocalRunner,
        max_num_workers=8,
        task=dict(type=OpenICLEvalTask, dump_details=True),
    ),
)
