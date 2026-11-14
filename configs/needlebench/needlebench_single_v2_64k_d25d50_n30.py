# 64K, depths 25 and 50, 30 trials each. Same generator settings as the July 64K grid
# (needlebench_single_phase2_64k.py) except depths_list and num_repeats_per_file.
# Trial k is seeded with k (origin.py: random.seed(counter)), so trials 0-9 are the
# exact July trials of job 271582 and must reproduce its predictions.
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.datasets.needlebench.origin import NeedleBenchOriginDataset
from opencompass.datasets.needlebench.origin import NeedleBenchOriginEvaluator
from opencompass.datasets.needlebench.origin import needlebench_postprocess
from opencompass.datasets.needlebench.origin import needlebench_dataset_postprocess

needlebench_reader_cfg = dict(input_columns=['prompt'], output_column='answer')

needlebench_infer_cfg = dict(
    prompt_template=dict(type=PromptTemplate, template=dict(round=[dict(role='HUMAN', prompt='{prompt}')])),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer),
)

needlebench_eval_cfg = dict(
    evaluator=dict(type=NeedleBenchOriginEvaluator),
    pred_postprocessor=dict(type=needlebench_postprocess),
    dataset_postprocessor=dict(type=needlebench_dataset_postprocess),
    pred_role='BOT',
)

context_lengths = [64000]
depths_list = [25, 50]

needlebench_en_datasets = []
for length in context_lengths:
    for depth in depths_list:
        needlebench_en_datasets.append({
            'abbr': f'Length{length}Depth{depth}_origin_en_128k',
            'type': NeedleBenchOriginDataset,
            'path': 'opencompass/needlebench',
            'length': length,
            'depth': depth,
            'tokenizer_model': 'gpt-4',
            'file_list': ['en_un_asr.jsonl'],
            'num_repeats_per_file': 30,
            'length_buffer': 600,
            'guide': True,
            'language': 'English',
            'needle_file_name': 'needles.jsonl',
            'reader_cfg': needlebench_reader_cfg,
            'infer_cfg': needlebench_infer_cfg,
            'eval_cfg': needlebench_eval_cfg,
        })
