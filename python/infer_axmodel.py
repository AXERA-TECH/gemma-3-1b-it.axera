import torch
from transformers import AutoConfig, AutoTokenizer
import numpy as np
import os
from typing import List, Tuple
from axengine import InferenceSession
from ml_dtypes import bfloat16
from utils.infer_func import InferManager
import argparse


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Model configuration parameters")
    parser.add_argument("--hf_model", type=str, default="./gemma-3-1b-it/",
                        help="Path to HuggingFace model")
    parser.add_argument("--axmodel_path", type=str, default="./gemma-3-1b-it_axmodel/",
                        help="Path to save compiled axmodel of llama model")
    parser.add_argument("-q", "--question", type=str, default="请用中文介绍一下你自己.",
                        help="Your question that you want to ask the model.")
    args = parser.parse_args()

    hf_model_path = args.hf_model
    axmodel_path = args.axmodel_path
    prompt = args.question

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embeds = np.load(os.path.join(axmodel_path, "model.embed_tokens.weight.npy"))

    # load the tokenizer and the model
    tokenizer = AutoTokenizer.from_pretrained(hf_model_path)
    cfg = AutoConfig.from_pretrained(hf_model_path, trust_remote_code=True)

    eos_token_id = None
    if isinstance(cfg.eos_token_id, list) and len(cfg.eos_token_id) > 1:
        eos_token_id = cfg.eos_token_id 

    ######################################################################
    # Gemma-3
    if "gemma3" in cfg.model_type.lower():
        messages = [
            [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "You are a helpful assistant."},]
                },
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt},]
                },
            ],
        ]

        model_inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        # model_inputs = tokenizer([text], return_tensors="pt").to(device)
        input_ids = model_inputs.input_ids

    # Gemma-2
    if "gemma2" in cfg.model_type.lower():
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    ######################################################################

    token_ids = input_ids[0].cpu().numpy().tolist()
    token_len = len(token_ids)
    prefill_data = np.take(embeds, token_ids, axis=0)
    prefill_data = prefill_data.astype(bfloat16)

    imer = InferManager(cfg, axmodel_path)

    token_ids = imer.prefill(tokenizer, token_ids, prefill_data, slice_len=128)
    imer.decode(tokenizer, token_ids, embeds, slice_len=128, eos_token_id=eos_token_id)
    print("\n")
