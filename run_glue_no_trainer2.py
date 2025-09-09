# coding=utf-8
# Copyright 2021 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Finetuning a 🤗 Transformers model for sequence classification on GLUE."""

import argparse
import json
import logging
import math
import os
import sys 
import random
import pickle
from pathlib import Path
import torch.nn as nn

import torch.distributed as dist
import datasets
import numpy as np
import evaluate
import torch
from accelerate import DistributedDataParallelKwargs
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from datasets import load_dataset, load_from_disk, concatenate_datasets
from huggingface_hub import HfApi
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import transformers
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PretrainedConfig,
    SchedulerType,
    default_data_collator,
    get_scheduler,
)
from transformers.utils import check_min_version, send_example_telemetry
from transformers.utils.versions import require_version
from loralib import RankAllocator 

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    from tensorboardX import SummaryWriter

# Will error if the minimal version of Transformers is not installed. Remove at your own risks.
# check_min_version("4.48.0.dev0")

torch.autograd.set_detect_anomaly(True)
# import warnings
# warnings.filterwarnings("ignore")

logger = get_logger(__name__)

require_version("datasets>=1.8.0", "To fix: pip install -r examples/pytorch/text-classification/requirements.txt")

task_to_keys = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Finetune a transformers model on a text classification task")
    parser.add_argument(
        "--task_name",
        type=str,
        default=None,
        help="The name of the glue task to train on.",
        choices=list(task_to_keys.keys()),
    )
    parser.add_argument(
        "--train_file", type=str, default=None, help="A csv or a json file containing the training data."
    )
    parser.add_argument(
        "--validation_file", type=str, default=None, help="A csv or a json file containing the validation data."
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help=(
            "The maximum total input sequence length after tokenization. Sequences longer than this will be truncated,"
            " sequences shorter will be padded if `--pad_to_max_length` is passed."
        ),
    )
    parser.add_argument(
        "--pad_to_max_length",
        action="store_true",
        help="If passed, pad all samples to `max_length`. Otherwise, dynamic padding is used.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=True,
    )
    parser.add_argument(
        "--use_slow_tokenizer",
        action="store_true",
        help="If passed, will use a slow tokenizer (not backed by the 🤗 Tokenizers library).",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Total number of training epochs to perform.")
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
        help="The scheduler type to use.",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument(
        "--num_warmup_steps", type=int, default=0, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument("--output_dir", type=str, default=None, help="Where to store the final model.")
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument(
        "--hub_model_id", type=str, help="The name of the repository to keep in sync with the local `output_dir`."
    )
    parser.add_argument("--hub_token", type=str, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--trust_remote_code",
        type=bool,
        default=False,
        help=(
            "Whether or not to allow for custom models defined on the Hub in their own modeling files. This option "
            "should only be set to `True` for repositories you trust and in which you have read the code, as it will "
            "execute code present on the Hub on your local machine."
        ),
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=str,
        default=None,
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="If the training should continue from a checkpoint folder.",
    )
    parser.add_argument(
        "--with_tracking",
        action="store_true",
        help="Whether to enable experiment trackers for logging.",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="all",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`,'
            ' `"wandb"`, `"comet_ml"` and `"clearml"`. Use `"all"` (default) to report to all integrations. '
            "Only applicable when `--with_tracking` is passed."
        ),
    )
    parser.add_argument(
        "--ignore_mismatched_sizes",
        action="store_true",
        help="Whether or not to enable to load a pretrained model whose head dimensions are different.",
    )
    # LoRA Auguments
    parser.add_argument(
        "--apply_lora",
        action="store_true",
        help="Whether to apply lora.",
    )
    parser.add_argument(
        "--lora_type",
        type=str,
        default="frd",
        help="The lora type: frd or svd.",
    )
    parser.add_argument(
        "--lora_module",
        type=str,
        default="q_proj,v_proj", 
        help="The modules applying lora: q_proj,k_proj,v_proj,out_proj,fc1,fc2",
    )
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA r")
    parser.add_argument("--lora_path", type=str, default=None, help="LoRA path.")
    parser.add_argument("--cls_dropout", type=float, default=0.0, help="Dropout.")
    parser.add_argument("--reg_loss_wgt", type=float, default=0.0, help="Regularization Loss Weight")
    parser.add_argument("--reg_orth_coef", type=float, default=0.0, help="Regularization Orthogonal Coefficient")
    # ILoRA Auguments
    parser.add_argument(
        "--apply_rank_setup",
        action="store_true",
        help="Whether to apply rank setup or not.",
    )
    parser.add_argument("--target_rank", type=int, default=8, help="Average target Rank")
    parser.add_argument("--target_total_rank", type=int, default=None, help="Speficify the total target rank")
    parser.add_argument("--init_warmup", type=int, default=5000, help="Total step of initial wamrup")
    parser.add_argument("--final_warmup", type=int, default=15000, help="Tottal step of final fine-tuning")
    parser.add_argument("--mask_interval", type=int, default=10, help="Masking interval")
    parser.add_argument("--beta1", type=float, default=0.85, help="The coefficient of EMA")
    parser.add_argument("--beta2", type=float, default=0.85, help="The coefficient of EMA")
    parser.add_argument("--tb_writter_loginterval", type=int, default=500, help="")
    
    parser.add_argument(
        "--local_data_dir", 
        type=str, 
        default="/path/to/glue_data",
        help="Path to local GLUE datasets"
    )
    parser.add_argument(
        "--metric_path",
        type=str,
        default="/path/to/glue_metrics",
        help="Path to local metrics"
    )

    args = parser.parse_args()

    # Sanity checks
    if args.task_name is None and args.train_file is None and args.validation_file is None:
        raise ValueError("Need either a task name or a training/validation file.")
    else:
        if args.train_file is not None:
            extension = args.train_file.split(".")[-1]
            assert extension in ["csv", "json"], "`train_file` should be a csv or a json file."
        if args.validation_file is not None:
            extension = args.validation_file.split(".")[-1]
            assert extension in ["csv", "json"], "`validation_file` should be a csv or a json file."

    if args.push_to_hub:
        assert args.output_dir is not None, "Need an `output_dir` to create a repo when `--push_to_hub` is passed."

    return args

def compute_frd_orth_regu(model):
    regu_loss = None
    num_param = 0
    for n,p in model.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            para_cov = p @ p.T if "lora_A" in n else p.T @ p 
            norm_dim = 1 if "lora_A" in n else 0 
            para_norm = p.norm(p="fro", dim=norm_dim) 
            epsilon = 1e-30 
            cov_coef = para_cov.abs()/(para_norm.view(1,-1)*para_norm.view(-1,1)+epsilon)
            d = cov_coef.shape[0]
            orth_coef = (cov_coef.sum() - cov_coef.trace())/(d*d-d) 
            num_param += 1
            if regu_loss is None:
                regu_loss = orth_coef 
            else:
                regu_loss += orth_coef
    return regu_loss / num_param


def compute_svd_orth_regu(model):
    regu_loss = None 
    num_param = 0 
    for n,p in model.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            para_cov = p @ p.T if "lora_A" in n else p.T @ p 
            I = torch.eye(*para_cov.size(), out=torch.empty_like(para_cov))
            I.requires_grad = False
            num_param += 1
            loss = torch.norm(para_cov - I, p="fro")  
            if regu_loss is None:
                regu_loss = loss
            else:
                regu_loss = regu_loss + loss
    return regu_loss/num_param if num_param > 0 else 0


def main():
    args = parse_args()
    print(f"Is initialized: {dist.is_initialized()}", flush=True)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # 2. 初始化进程组
    torch.distributed.init_process_group(backend="nccl", init_method="env://")
    print(f"Rank {local_rank}: GPU {local_rank} ready", flush=True)

    # 3. 测试通信
    tensor = torch.tensor([local_rank], device=device)
    torch.distributed.all_reduce(tensor)
    print(f"Rank {local_rank}: all_reduce result: {tensor.item()}", flush=True)


    # Sending telemetry. Tracking the example usage helps us better allocate resources to maintain them. The
    # information sent is the one passed as arguments along with your Python/PyTorch versions.
    send_example_telemetry("run_glue_no_trainer", args)

    # Initialize the accelerator. We will let the accelerator handle device placement for us in this example.
    # If we're using tracking, we also need to initialize it here and it will by default pick up all supported trackers
    # in the environment
    

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)


    accelerator = (
        Accelerator(log_with=args.report_to, project_dir=args.output_dir, kwargs_handlers=[ddp_kwargs]) if args.with_tracking else Accelerator()
    )
    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    logging.info(args.output_dir)
    
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    if accelerator.is_main_process:
        tb_writter = SummaryWriter(log_dir=os.path.join(args.output_dir, "tensorboard"))
    else:
        tb_writter = None

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.push_to_hub:
            # Retrieve of infer repo_name
            repo_name = args.hub_model_id
            if repo_name is None:
                repo_name = Path(args.output_dir).absolute().name
            # Create repo and retrieve repo_id
            api = HfApi()
            repo_id = api.create_repo(repo_name, exist_ok=True, token=args.hub_token).repo_id

            with open(os.path.join(args.output_dir, ".gitignore"), "w+") as gitignore:
                if "step_*" not in gitignore:
                    gitignore.write("step_*\n")
                if "epoch_*" not in gitignore:
                    gitignore.write("epoch_*\n")
        elif args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    # Get the datasets: you can either provide your own CSV/JSON training and evaluation files (see below)
    # or specify a GLUE benchmark task (the dataset will be downloaded automatically from the datasets Hub).

    # For CSV/JSON files, this script will use as labels the column called 'label' and as pair of sentences the
    # sentences in columns called 'sentence1' and 'sentence2' if such column exists or the first two columns not named
    # label if at least two columns are provided.

    # If the CSVs/JSONs contain only one non-label column, the script does single sentence classification on this
    # single column. You can easily tweak this behavior (see below)

    # In distributed training, the load_dataset function guarantee that only one local process can concurrently
    # download the dataset.
    if args.task_name is not None:
        # 假设GLUE数据已下载到本地路径 /path/to/glue_data
        data_path = os.path.join(f"/mnt/beegfs/data/yunfei/glue/", args.task_name)
        raw_datasets = load_from_disk(data_path)
    else:
        # Loading the dataset from local csv or json file.
        data_files = {}
        if args.train_file is not None:
            data_files["train"] = args.train_file
        if args.validation_file is not None:
            data_files["validation"] = args.validation_file
        extension = (args.train_file if args.train_file is not None else args.validation_file).split(".")[-1]
        raw_datasets = load_dataset(extension, data_files=data_files)
    
    # if args.task_name is not None:
    #     # Downloading and loading a dataset from the hub.
    #     raw_datasets = load_dataset("nyu-mll/glue", args.task_name)
    # else:
    #     # Loading the dataset from local csv or json file.
    #     data_files = {}
    #     if args.train_file is not None:
    #         data_files["train"] = args.train_file
    #     if args.validation_file is not None:
    #         data_files["validation"] = args.validation_file
    #     extension = (args.train_file if args.train_file is not None else args.validation_file).split(".")[-1]
    #     raw_datasets = load_dataset(extension, data_files=data_files)
    # # See more about loading any type of standard or custom dataset at
    # # https://huggingface.co/docs/datasets/loading_datasets.

    # Labels
    if args.task_name is not None:
        is_regression = args.task_name == "stsb"
        if not is_regression:
            label_list = raw_datasets["train"].features["label"].names
            num_labels = len(label_list)
        else:
            num_labels = 1
    else:
        # Trying to have good defaults here, don't hesitate to tweak to your needs.
        is_regression = raw_datasets["train"].features["label"].dtype in ["float32", "float64"]
        if is_regression:
            num_labels = 1
        else:
            # A useful fast method:
            # https://huggingface.co/docs/datasets/package_reference/main_classes.html#datasets.Dataset.unique
            label_list = raw_datasets["train"].unique("label")
            label_list.sort()  # Let's sort it for determinism
            num_labels = len(label_list)

    # Load pretrained model and tokenizer
    #
    # In distributed training, the .from_pretrained methods guarantee that only one local process can concurrently
    # download model & vocab.
    config = AutoConfig.from_pretrained(
        args.model_name_or_path,
        num_labels=num_labels,
        finetuning_task=args.task_name,
        # trust_remote_code=args.trust_remote_code,
        cls_dropout=args.cls_dropout,
        apply_lora=args.apply_lora,
        lora_type=args.lora_type, 
        lora_module=args.lora_module, 
        lora_alpha=args.lora_alpha,
        lora_r=args.lora_r,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path, use_fast=not args.use_slow_tokenizer, trust_remote_code=args.trust_remote_code
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    config.pad_token_id = tokenizer.pad_token_id
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        from_tf=bool(".ckpt" in args.model_name_or_path),
        config=config,
        # ignore_mismatched_sizes=args.ignore_mismatched_sizes,
        trust_remote_code=args.trust_remote_code,
    )

    trainable_params = []
    if args.apply_lora:
        if args.lora_path is not None:
            lora_state_dict = torch.load(args.lora_path)
            logger.info(f"Apply LoRA state dict from {args.lora_path}.")
            logger.info(lora_state_dict.keys())
            model.load_state_dict(lora_state_dict, strict=False)
        trainable_params.append('lora')

    num_param = 0 
    if len(trainable_params) > 0:
        for name, param in model.named_parameters():
            if name.startswith('deberta') or name.startswith('roberta') or name.startswith('model'):
                param.requires_grad = False
                for trainable_param in trainable_params:
                    if trainable_param in name:
                        param.requires_grad = True
                        sub_num_param = 1 
                        for dim in param.shape:
                            sub_num_param *= dim  
                        num_param += sub_num_param 
                        break
            else:
                param.requires_grad = True
    else:
        for name, param in model.named_parameters():
            sub_num_param = 1 
            for dim in param.shape:
                sub_num_param *= dim  
            num_param += sub_num_param
    logger.info("Number of Trainable Parameters: %d"%(int(num_param))) 
    if tb_writter is not None: 
        tb_writter.add_scalar("train/num_train_param", num_param, 0)   

    # Preprocessing the datasets
    if args.task_name is not None:
        sentence1_key, sentence2_key = task_to_keys[args.task_name]
    else:
        # Again, we try to have some nice defaults but don't hesitate to tweak to your use case.
        non_label_column_names = [name for name in raw_datasets["train"].column_names if name != "label"]
        if "sentence1" in non_label_column_names and "sentence2" in non_label_column_names:
            sentence1_key, sentence2_key = "sentence1", "sentence2"
        else:
            if len(non_label_column_names) >= 2:
                sentence1_key, sentence2_key = non_label_column_names[:2]
            else:
                sentence1_key, sentence2_key = non_label_column_names[0], None

    # Some models have set the order of the labels to use, so let's make sure we do use it.
    label_to_id = None
    if (
        model.config.label2id != PretrainedConfig(num_labels=num_labels).label2id
        and args.task_name is not None
        and not is_regression
    ):
        # Some have all caps in their config, some don't.
        label_name_to_id = {k.lower(): v for k, v in model.config.label2id.items()}
        if sorted(label_name_to_id.keys()) == sorted(label_list):
            logger.info(
                f"The configuration of the model provided the following label correspondence: {label_name_to_id}. "
                "Using it!"
            )
            label_to_id = {i: label_name_to_id[label_list[i]] for i in range(num_labels)}
        else:
            logger.warning(
                "Your model seems to have been trained with labels, but they don't match the dataset: "
                f"model labels: {sorted(label_name_to_id.keys())}, dataset labels: {sorted(label_list)}."
                "\nIgnoring the model labels as a result.",
            )
    elif args.task_name is None and not is_regression:
        label_to_id = {v: i for i, v in enumerate(label_list)}

    if label_to_id is not None:
        model.config.label2id = label_to_id
        model.config.id2label = {id: label for label, id in config.label2id.items()}
    elif args.task_name is not None and not is_regression:
        model.config.label2id = {l: i for i, l in enumerate(label_list)}
        model.config.id2label = {id: label for label, id in config.label2id.items()}

    padding = "max_length" if args.pad_to_max_length else False

    def preprocess_function(examples):  
        # Tokenize the texts  
        texts = (  
            (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])  
        )  
        result = tokenizer(*texts, padding='max_length', max_length=args.max_length, truncation=True)  
        
        if "label" in examples:  
            if label_to_id is not None:  
                result["labels"] = [label_to_id[l] for l in examples["label"]]  
            else:  
                result["labels"] = examples["label"]  
        return result 

    with accelerator.main_process_first():
        processed_datasets = raw_datasets.map(
            preprocess_function,
            batched=True,
            remove_columns=raw_datasets["train"].column_names,
            desc="Running tokenizer on dataset",
        )
        
        
    all_train_dataset = processed_datasets["train"]

    logger.info(len(all_train_dataset))
    logger.info(f"Type of all_train_dataset: {type(all_train_dataset)}")
    train_test_split_result = all_train_dataset.train_test_split(test_size=0.5, seed=args.seed)


    all_dataset = concatenate_datasets([processed_datasets["train"], processed_datasets["validation_matched" if args.task_name == "mnli" else "validation"]])
    ratio = len(processed_datasets["train"]) / len(all_dataset)
    ratio = 0.6
    logger.info(ratio)
    train_test_split_result2 = all_dataset.train_test_split(test_size=1-ratio, seed=args.seed)
    train_test_split_result3 = train_test_split_result2['train'].train_test_split(test_size=0.5, seed=args.seed)


    if args.lora_type == "svd" and args.apply_rank_setup:
        #train_dataset = processed_datasets["train"]
        #eval_dataset = processed_datasets["validation_matched" if args.task_name == "mnli" else "validation"]
        train_dataset = train_test_split_result3['train']
        eval_dataset = train_test_split_result3['test']
        logger.info(len(train_dataset))
    else:
        #train_dataset = processed_datasets["train"]
        #eval_dataset = processed_datasets["validation_matched" if args.task_name == "mnli" else "validation"]
        train_dataset = train_test_split_result2['train']
        eval_dataset = train_test_split_result2['test']

    # train_dataset = processed_datasets["train"]
    # eval_dataset = processed_datasets["validation_matched" if args.task_name == "mnli" else "validation"]

    # Log a few random samples from the training set:
    for index in random.sample(range(len(train_dataset)), 3):
        logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")

    # DataLoaders creation:
    if args.pad_to_max_length:
        # If padding was already done ot max length, we use the default data collator that will just convert everything
        # to tensors.
        data_collator = default_data_collator
    else:
        # Otherwise, `DataCollatorWithPadding` will apply dynamic padding for us (by padding to the maximum length of
        # the samples passed). When using mixed precision, we add `pad_to_multiple_of=8` to pad all tensors to multiple
        # of 8s, which will enable the use of Tensor Cores on NVIDIA hardware with compute capability >= 7.5 (Volta).
        # For fp8, we pad to multiple of 16.
        if accelerator.mixed_precision == "fp8":
            pad_to_multiple_of = 16
        elif accelerator.mixed_precision != "no":
            pad_to_multiple_of = 8
        else:
            pad_to_multiple_of = None
        data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=pad_to_multiple_of)

    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=data_collator, batch_size=args.per_device_train_batch_size
    )
    eval_dataloader = DataLoader(eval_dataset, collate_fn=data_collator, batch_size=args.per_device_eval_batch_size)

    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    # Prepare everything with our `accelerator`.
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )

    if args.lora_type == "svd" and args.apply_rank_setup:
        rankallocator = RankAllocator(
            model, 
            lora_r=args.lora_r,
            target_rank=args.target_rank,
            init_warmup=args.init_warmup, 
            final_warmup=args.final_warmup,
            mask_interval=args.mask_interval, 
            beta1=args.beta1, 
            beta2=args.beta2, 
            target_total_rank=args.target_total_rank, 
            tb_writter=tb_writter, 
            tb_writter_loginterval=args.tb_writter_loginterval,
        )
    else:
        rankallocator = None
        
    if rankallocator is None:
        loaded_rank_pattern = {}
        # x = args.test_object
        with open(os.path.join(args.output_dir, f'{args.task_name}_{args.lora_r}_rank_dict.pkl'), 'rb') as f:  
            loaded_rank = pickle.load(f) 
            logger.info(loaded_rank)
        for n, p in model.named_parameters():  
            # logger.info(n)
            if "loraE_mask" in n:  # 检查参数名称 
                logger.info(n)
                name_key = n.replace("loraE_mask", "lora_E")
                if name_key in loaded_rank:  # 确保字典中有对应的键
                    logger.info(loaded_rank[name_key])
                    logger.info(loaded_rank[name_key].data)

                    device = p.data.device
                    mask_tensor1 = (loaded_rank[name_key].data == 0.0).to(device)
                    p.data.masked_fill_(mask_tensor1, 0)  # 将字典中的值复制到参数 p

                    mask_tensor2 = (loaded_rank[name_key].data != 0.0).to(device)
                    p.data.masked_fill_(mask_tensor2, 1)  # 将字典中的值复制到参数 p
                    # logger.info(p.data)
                    # logger.info(loaded_rank[name_key].data)
                    ranknum = (loaded_rank[name_key].data!=0.0).sum().item()
                    loaded_rank_pattern[n] = ranknum
                    p.requires_grad = False
                else:  
                    print(f"Warning: {name_key} not found in _dict")  # 如果没有找到对应的键，可以选择打印警告  
        logger.info(loaded_rank_pattern)
        
    if rankallocator is not None:
        for n, p in model.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                nn.init.normal_(p, mean = 0.0, std = 0.02)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if rankallocator is not None:
        rankallocator.set_total_step(args.max_train_steps)

    # Figure out how many steps we should save the Accelerator states
    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and checkpointing_steps.isdigit():
        checkpointing_steps = int(checkpointing_steps)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if args.with_tracking:
        experiment_config = vars(args)
        # TensorBoard cannot log Enums, need the raw value
        experiment_config["lr_scheduler_type"] = experiment_config["lr_scheduler_type"].value
        accelerator.init_trackers("glue_no_trainer", experiment_config)

    # Get the metric function
    if args.task_name is not None:
        metric = evaluate.load(
            path=os.path.join(f"/mnt/beegfs/data/yunfei/metric", "glue.py"),
            config_name=args.task_name
        )
    else:
        metric = evaluate.load("accuracy")
    
    
    # if args.task_name is not None:
    #     metric = evaluate.load("glue", args.task_name)
    # else:
    #     metric = evaluate.load("accuracy")

    # Train!
    total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    completed_steps = 0
    starting_epoch = 0
    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint is not None or args.resume_from_checkpoint != "":
            checkpoint_path = args.resume_from_checkpoint
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = [f.name for f in os.scandir(os.getcwd()) if f.is_dir()]
            dirs.sort(key=os.path.getctime)
            path = dirs[-1]  # Sorts folders by date modified, most recent checkpoint is the last
            checkpoint_path = path
            path = os.path.basename(checkpoint_path)

        accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")
        accelerator.load_state(checkpoint_path)
        # Extract `epoch_{i}` or `step_{i}`
        training_difference = os.path.splitext(path)[0]

        if "epoch" in training_difference:
            starting_epoch = int(training_difference.replace("epoch_", "")) + 1
            resume_step = None
            completed_steps = starting_epoch * num_update_steps_per_epoch
        else:
            # need to multiply `gradient_accumulation_steps` to reflect real steps
            resume_step = int(training_difference.replace("step_", "")) * args.gradient_accumulation_steps
            starting_epoch = resume_step // len(train_dataloader)
            completed_steps = resume_step // args.gradient_accumulation_steps
            resume_step -= starting_epoch * len(train_dataloader)

    # update the progress_bar if load from checkpoint
    progress_bar.update(completed_steps)

    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        if args.with_tracking:
            total_loss = 0
        if args.resume_from_checkpoint and epoch == starting_epoch and resume_step is not None:
            # We skip the first `n` batches in the dataloader when resuming from a checkpoint
            active_dataloader = accelerator.skip_first_batches(train_dataloader, resume_step)
        else:
            active_dataloader = train_dataloader
        if rankallocator is None:
            for step, batch in enumerate(train_dataloader):
                if args.resume_from_checkpoint and epoch == starting_epoch:
                    if resume_step is not None and step < resume_step:
                        completed_steps += 1
                        continue
                outputs = model(**batch)
                loss = outputs.loss
                if args.with_tracking:
                    step_loss = loss.detach().item()
                    total_loss += loss.detach().float()
                loss = loss / args.gradient_accumulation_steps

                if args.apply_lora and args.reg_orth_coef>0:
                    if args.lora_type=="frd": 
                        regu_loss = compute_frd_orth_regu(model)
                    elif args.lora_type=="svd":
                        regu_loss = compute_svd_orth_regu(model)
                    else:
                        raise ValueError("Unimplemented Lora Type: %s"%args.lora_type)
                    regu_loss_step = regu_loss.detach().item() 
                else:
                    regu_loss = 0.0 
                    regu_loss_step = 0.0 

                accelerator.backward(loss+regu_loss)

                if step % args.gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
                    progress_bar.update(1)
                    completed_steps += 1

                    if tb_writter is not None and completed_steps % args.tb_writter_loginterval == 0:
                        tb_writter.add_scalar("train/loss", step_loss, completed_steps)
                        tb_writter.add_scalar("train/regu_loss", regu_loss_step, completed_steps)

                if isinstance(checkpointing_steps, int):
                    if completed_steps % checkpointing_steps == 0:
                        output_dir = f"step_{completed_steps }"
                        if args.output_dir is not None:
                            output_dir = os.path.join(args.output_dir, output_dir)
                        accelerator.save_state(output_dir)

                if completed_steps >= args.max_train_steps:
                    break

            # logger.info(mask_threshold)
        else:
            for step, (batch, eval_batch) in enumerate(zip(train_dataloader, eval_dataloader)):
                if args.resume_from_checkpoint and epoch == starting_epoch:
                    if resume_step is not None and step < resume_step:
                        completed_steps += 1
                        continue

                if step % args.gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                    if rankallocator is not None:
                        curr_rank, mask_threshold, rank_dict = rankallocator.update_and_mask(model, completed_steps, eval_batch)
                        # logger.info(rank_dict)
                        rank_dictionary = {}
                        if rank_dict != {}:
                            rank_dictionary = rank_dict
                        optimizer.zero_grad()
                        outputs = model(**batch)
                        loss = outputs.loss
                        if args.with_tracking:
                            step_loss = loss.detach().item()
                            total_loss += loss.detach().float()
                        regu_loss = compute_svd_orth_regu(model)
                        
                        # logger.info(regu_loss)
                        # logger.info(loss)

                        loss_item = loss + regu_loss
                        loss_item.backward(retain_graph=False)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
                    progress_bar.update(1)
                    completed_steps += 1

                if isinstance(checkpointing_steps, int):
                    if completed_steps % checkpointing_steps == 0:
                        output_dir = f"step_{completed_steps }"
                        if args.output_dir is not None:
                            output_dir = os.path.join(args.output_dir, output_dir)
                        accelerator.save_state(output_dir)

                if completed_steps >= args.max_train_steps:
                    break

            

        model.eval()
        samples_seen = 0
        eval_total_loss = 0
        for step, batch in enumerate(eval_dataloader):
            with torch.no_grad():
                outputs = model(**batch)
                loss = outputs.loss
                if args.with_tracking:
                    eval_total_loss += loss.detach().float()
            predictions = outputs.logits.argmax(dim=-1) if not is_regression else outputs.logits.squeeze()
            predictions, references = accelerator.gather((predictions, batch["labels"]))
            # If we are in a multiprocess environment, the last batch has duplicates
            if accelerator.num_processes > 1:
                if step == len(eval_dataloader) - 1:
                    predictions = predictions[: len(eval_dataloader.dataset) - samples_seen]
                    references = references[: len(eval_dataloader.dataset) - samples_seen]
                else:
                    samples_seen += references.shape[0]
            metric.add_batch(
                predictions=predictions,
                references=references,
            )

        result = metric.compute()
        if len(result) > 1:
                result["combined_score"] = np.mean(list(result.values())).item()
        result["eval_loss"] = eval_total_loss.item() / len(eval_dataloader)
        
        logger.info(result)

        if args.with_tracking:
            accelerator.log(
                {
                    "accuracy" if args.task_name is not None else "glue": result,
                    "train_loss": total_loss.item() / len(train_dataloader),
                    "epoch": epoch,
                    "step": completed_steps,
                },
                step=completed_steps,
            )

        if args.push_to_hub and epoch < args.num_train_epochs - 1:
            accelerator.wait_for_everyone()
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.save_pretrained(
                args.output_dir, is_main_process=accelerator.is_main_process, save_function=accelerator.save
            )
            if accelerator.is_main_process:
                tokenizer.save_pretrained(args.output_dir)
                api.upload_folder(
                    commit_message=f"Training in progress epoch {epoch}",
                    folder_path=args.output_dir,
                    repo_id=repo_id,
                    repo_type="model",
                    token=args.hub_token,
                )

        if args.checkpointing_steps == "epoch":
            output_dir = f"epoch_{epoch}"
            if args.output_dir is not None:
                output_dir = os.path.join(args.output_dir, output_dir)
            accelerator.save_state(output_dir)

    if args.output_dir is not None:
        accelerator.wait_for_everyone()
        unwrapped_model = accelerator.unwrap_model(model)
        unwrapped_model.save_pretrained(
            args.output_dir, is_main_process=accelerator.is_main_process, save_function=accelerator.save
        )
        if accelerator.is_main_process:
            tokenizer.save_pretrained(args.output_dir)
            if args.push_to_hub:
                api.upload_folder(
                    commit_message="End of training",
                    folder_path=args.output_dir,
                    repo_id=repo_id,
                    repo_type="model",
                    token=args.hub_token,
                )

    if args.with_tracking:
        accelerator.end_training()

    if args.task_name == "mnli":
        # Final evaluation on mismatched validation set
        eval_dataset = processed_datasets["validation_mismatched"]
        eval_dataloader = DataLoader(
            eval_dataset, collate_fn=data_collator, batch_size=args.per_device_eval_batch_size
        )
        eval_dataloader = accelerator.prepare(eval_dataloader)

        model.eval()
        eval_total_loss = 0
        for step, batch in enumerate(eval_dataloader):
            outputs = model(**batch)
            loss = outputs.loss
            if args.with_tracking:
                eval_total_loss += loss.detach().float()
            predictions = outputs.logits.argmax(dim=-1)
            metric.add_batch(
                predictions=accelerator.gather(predictions),
                references=accelerator.gather(batch["labels"]),
            )

        result = metric.compute()
        if len(result) > 1:
                result["combined_score"] = np.mean(list(result.values())).item()
        result["eval_loss"] = eval_total_loss.item() / len(eval_dataloader)
        logger.info(f"mnli-mm: {result}")

    if args.output_dir is not None:
        all_results = {f"eval_{k}": v for k, v in result.items()}
        with open(os.path.join(args.output_dir, "all_results.json"), "w") as f:
            json.dump(all_results, f)
            
    if rankallocator is not None: 
        rank_pat = {}
        rank_pat = rankallocator.get_rank_pattern()
        logger.info(rank_pat)
        with open(os.path.join(args.output_dir, f'{args.task_name}_{args.lora_r}_rank_pattern.pkl'), 'wb') as f:  
            pickle.dump(rank_pat, f)
        with open(os.path.join(args.output_dir, f'{args.task_name}_{args.lora_r}_rank_dict.pkl'), 'wb') as f:  
            pickle.dump(rank_dictionary, f)   


if __name__ == "__main__":
    main()
