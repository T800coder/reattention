# B0: plain Llama-2-7B-chat, full attention, input cut to 3,500 tokens by keeping both ends.
# Identical to the July NTK baseline config (eval_reattn_mini_fullattn_ntk8.py, job 271315)
# except: rope_scaling None (no extension), long_bench_cat 3500, abbr and work_dir.
# 3,500 is LongBench's own max length for llama2-7b-chat-4k (config/model2maxlen.json);
# 3,500 + 500 output tokens fits the 4,096 window.
# Runs on the 16-bit package (re_attention). The NTK run predates the INT8 patch too.
from mmengine.config import read_base
from opencompass.partitioners import NaivePartitioner, SizePartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLInferTask, OpenICLEvalTask
from opencompass.models import ReAttentionCausalLM

import torch

with read_base():
    from opencompass.configs.datasets.longbench.longbenchhotpotqa.longbench_hotpotqa_gen import LongBench_hotpotqa_datasets
    from opencompass.configs.datasets.longbench.longbench2wikimqa.longbench_2wikimqa_gen import LongBench_2wikimqa_datasets
    from opencompass.configs.datasets.longbench.longbenchnarrativeqa.longbench_narrativeqa_gen import LongBench_narrativeqa_datasets
    from opencompass.configs.datasets.longbench.longbenchpassage_retrieval_en.longbench_passage_retrieval_en_gen import LongBench_passage_retrieval_en_datasets

datasets = sum((v for k, v in locals().items() if k.endswith('_datasets')), [])

models = [
    dict(
        type=ReAttentionCausalLM,
        abbr='llama2_7b-v2-b0-trunc3500',
        path='/home/rethinkingai-self/24b0400/models/Llama-2-7b-chat-hf',
        model_type='llama',
        tokenizer_path='/home/rethinkingai-self/24b0400/models/Llama-2-7b-chat-hf',
        tokenizer_kwargs=dict(padding_side='left', truncation_side='left',
                              use_fast=False, trust_remote_code=True),
        max_out_len=500,
        batch_size=1,
        model_kwargs=dict(device_map='auto', torch_dtype=torch.bfloat16, trust_remote_code=True),
        re_attn_config={
            'global_size': 32, 'mid_size': 1, 'span_size': 32,
            'local_size': 2048, 'chunk_size': 256,
            'first_prefill': 4096, 'recall_type': 'qk',
            'pe_original': False, 'q_cache_len': 0,
            'rope_scaling': None, 'recall_option': 'full_attn',
            'unique_option': 'group_unique',
            'key_compress_ratio': 1, 'value_compress_ratio': 1,
            'recall_clip': 63,
        },
        long_bench_cat=3500,
        prompt_format='{prompt}',
        batch_padding=False,
        run_cfg=dict(num_gpus=1, num_procs=1),
        chat_enable=False,
        attn_implementation='flash_attention_2',
    )
]

work_dir = './outputs/v2_b0_trunc3500/'

infer = dict(
    partitioner=dict(type=SizePartitioner, max_task_size=1000, gen_task_coef=15),
    runner=dict(type=LocalRunner, task=dict(type=OpenICLInferTask)),
)

eval = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(type=LocalRunner, max_num_workers=32,
                task=dict(type=OpenICLEvalTask, dump_details=True)),
)
