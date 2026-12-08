import os
import torch
import json
from tqdm import tqdm
import numpy as np
import random
import argparse
from datetime import datetime, timezone
from itertools import islice
os.environ["WANDB_DISABLED"] = "true"

from utils.process_args import process_args
from utils.device_utils import device_map_for, resolve_device
from utils.modelscope_hub import load_long_bench_task, resolve_model_path
from utils.resume import load_or_write_meta, read_valid_jsonl_count
from utils.tokenizer_utils import load_llama_tokenizer
from transformers import LlamaConfig, MistralConfig, AutoTokenizer


# This is the customized building prompt for chat models
def build_chat(tokenizer, prompt, model_name):
    # For results in KIVI paper (Llama, Llama-Chat, Mistral-7B-v0.1), we do not apply any special treatment to the prompt.
    # For lmsys/longchat-7b-v1.5-32k and mistralai/Mistral-7B-Instruct-v0.2, we need to rewrite the prompt a little bit.
    # Update: we add the template for the new llama-3-instruct model
    if "llama-3" in model_name.lower() and "instruct" in model_name.lower():
        messages = [
            {"role": "user", "content": prompt},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    elif "longchat" in model_name.lower():
        from fastchat.model import get_conversation_template
        conv = get_conversation_template("vicuna")
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
    elif "mistral-v0.2-instruct" in model_name.lower():
        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt

def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response

def get_pred(
    model,
    tokenizer,
    data,
    max_length,
    max_gen,
    prompt_format,
    dataset,
    device,
    model_name,
    start_index=0,
    out_file=None,
    pre_forward=None,
):
    preds = []
    # HuggingFace Dataset.__getitem__ with a slice returns a dict of columns,
    # not a Dataset, so use an iterator to skip completed samples.
    pending = islice(data, start_index, None)
    for json_obj in tqdm(pending, initial=start_index, total=len(data), desc=dataset):
        prompt = prompt_format.format(**json_obj)
        # truncate to fit max_length (we suggest truncate in the middle, since the left and right side may contain crucial instructions)
        tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
        # if "chatglm3" in model:
        #     tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]
        if len(tokenized_prompt) > max_length:
            half = int(max_length/2)
            prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
        if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]: # chat models are better off without build prompts on these tasks
            prompt = build_chat(tokenizer, prompt, model_name)
        input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        context_length = input.input_ids.shape[-1]
        if pre_forward is not None:
            pre_forward(model, input.input_ids)
        if dataset == "samsum": # prevent illegal output on samsum (model endlessly repeat "\nDialogue"), might be a prompting issue
            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                min_length=context_length+1,
                eos_token_id=[tokenizer.eos_token_id, tokenizer.encode("\n", add_special_tokens=False)[-1]],
            )[0]
        else:
            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
            )[0]
        pred = tokenizer.decode(output[context_length:], skip_special_tokens=True)
        pred = post_process(pred, model_name)
        record = {"pred": pred, "answers": json_obj["answers"], "all_classes": json_obj["all_classes"], "length": json_obj["length"]}
        if out_file is None:
            preds.append(record)
        else:
            out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_file.flush()
    return preds

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

if __name__ == '__main__':
    seed_everything(42)
    # args = parse_args()
    model2path = json.load(open("config/model2path.json", "r"))
    model2maxlen = json.load(open("config/model2maxlen.json", "r"))

    # define your model
    model_args, data_args, training_args = process_args()
    device = resolve_device(model_args.device)
    device_map = device_map_for(model_args.device, device)
    # print(model_args, data_args, training_args)
    data_source = data_args.data_source or model_args.model_source
    model_name = model_args.model_name_or_path.split("/")[-1]
    # Resolve the model id through the selected source (ModelScope by default).
    model_path = resolve_model_path(
        model_args.model_name_or_path,
        model_source=model_args.model_source,
        cache_dir=training_args.cache_dir,
    )
    # dtype = torch.bfloat16 if training_args.bf16 else torch.float
    dtype = torch.float16

    if 'llama' in model_args.model_name_or_path.lower() or 'longchat' in model_args.model_name_or_path.lower():
        config = LlamaConfig.from_pretrained(model_path)
        tokenizer = load_llama_tokenizer(model_path, model_args.model_name_or_path)
    elif 'mistral' in model_args.model_name_or_path.lower():
        config = MistralConfig.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path,
                                            use_fast=False,
                                            trust_remote_code=True)
    else:
        raise NotImplementedError
    
    if 'llama' in model_args.model_name_or_path.lower() or 'longchat' in model_args.model_name_or_path.lower():
        if model_args.k_bits < 16 and model_args.v_bits < 16:
            from models.llama_kivi import LlamaForCausalLM_KIVI
            config.k_bits = model_args.k_bits
            config.v_bits = model_args.v_bits
            config.group_size = model_args.group_size
            config.residual_length = model_args.residual_length
            config.use_flash = True # Note: We activate the flashattention to speed up the inference
            model = LlamaForCausalLM_KIVI.from_pretrained(
                pretrained_model_name_or_path=model_path,
                config=config,
                cache_dir=training_args.cache_dir,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                device_map=device_map,
            )
        else:
            from transformers import LlamaForCausalLM
            model = LlamaForCausalLM.from_pretrained(
                pretrained_model_name_or_path=model_path,
                config=config,
                cache_dir=training_args.cache_dir,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                use_flash_attention_2=True,
                device_map=device_map,
            )

    elif 'mistral' in model_args.model_name_or_path.lower():
        if model_args.k_bits < 16 and model_args.v_bits < 16:
            from models.mistral_kivi import MistralForCausalLM_KIVI
            config.k_bits = model_args.k_bits
            config.v_bits = model_args.v_bits
            config.group_size = model_args.group_size
            config.residual_length = model_args.residual_length
            config.use_flash = True
            model = MistralForCausalLM_KIVI.from_pretrained(
                pretrained_model_name_or_path=model_path,
                config=config,
                cache_dir=training_args.cache_dir,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                device_map=device_map,
            )
        else:
            from transformers import MistralForCausalLM
            model = MistralForCausalLM.from_pretrained(
                pretrained_model_name_or_path=model_path,
                config=config,
                cache_dir=training_args.cache_dir,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                use_flash_attention_2=True,
                device_map=device_map,
            )

    else:
        raise NotImplementedError

    #
    # Load model directly
    # tokenizer = AutoTokenizer.from_pretrained("togethercomputer/LLaMA-2-7B-32K")
    # model = AutoModelForCausalLM.from_pretrained("togethercomputer/LLaMA-2-7B-32K")

    model.eval()
    max_length = model2maxlen[model_name]
    if data_args.e:
        datasets = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report", "multi_news",
                    "trec", "triviaqa", "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
    else:
        datasets = ["triviaqa", "qasper", "trec", "samsum", "lcc", "repobench-p", "qmsum", "multi_news"]
    # we design specific prompt format and max generation length for each task, feel free to modify them to optimize model output
    dataset2prompt = json.load(open("config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("config/dataset2maxlen.json", "r"))

    resume = bool(data_args.resume)
    split_dir = "pred_e" if data_args.e else "pred"
    os.makedirs(split_dir, exist_ok=True)
    pred_dir = os.path.join(
        split_dir,
        f"{model_name}_{max_length}_{model_args.k_bits}bits_group{model_args.group_size}_residual{model_args.residual_length}",
    )
    os.makedirs(pred_dir, exist_ok=True)
    if not resume:
        # A fresh run must not leave old task files behind: a later --resume
        # would otherwise treat them as results of the new run.
        for name in datasets:
            stale = os.path.join(pred_dir, f"{name}.jsonl")
            if os.path.exists(stale):
                os.remove(stale)

    meta = {
        "model_name_or_path": model_args.model_name_or_path,
        "model_source": model_args.model_source,
        "data_source": data_source,
        "max_length": max_length,
        "k_bits": model_args.k_bits,
        "v_bits": model_args.v_bits,
        "group_size": model_args.group_size,
        "residual_length": model_args.residual_length,
        "e": bool(data_args.e),
        "dataset2maxlen": dataset2maxlen,
        "dataset2prompt": dataset2prompt,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path = os.path.join(pred_dir, "run_meta.json")
    try:
        validated = load_or_write_meta(meta_path, meta, resume=resume)
    except ValueError as exc:
        raise SystemExit(f"[resume] {exc}") from exc
    if resume:
        if validated:
            print(f"[resume] validated {meta_path}")
        else:
            print(f"[resume] no previous metadata; wrote {meta_path}")

    for dataset in datasets:
        if data_args.e:
            data = load_long_bench_task(
                f"{dataset}_e",
                split="test",
                data_source=data_source,
                data_dir=data_args.data_dir,
                cache_dir=training_args.cache_dir,
            )
        else:
            data = load_long_bench_task(
                dataset,
                split="test",
                data_source=data_source,
                data_dir=data_args.data_dir,
                cache_dir=training_args.cache_dir,
            )
        out_path = os.path.join(pred_dir, f"{dataset}.jsonl")
        total = len(data)
        done = 0
        if resume:
            try:
                done = read_valid_jsonl_count(out_path, expected_total=total)
            except ValueError as exc:
                raise SystemExit(f"[resume] {exc}") from exc
            if done >= total:
                print(f"[resume] skip completed {dataset}: {done}/{total}")
                continue
            print(f"[resume] {dataset}: {done}/{total}")
        mode = "a" if done else "w"
        with open(out_path, mode, encoding="utf-8") as out_file:
            get_pred(
                model,
                tokenizer,
                data,
                max_length,
                dataset2maxlen[dataset],
                dataset2prompt[dataset],
                dataset,
                device,
                model_name,
                start_index=done,
                out_file=out_file,
            )