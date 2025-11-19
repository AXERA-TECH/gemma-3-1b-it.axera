# Load model directly
from transformers import AutoTokenizer, Gemma3ForCausalLM
import torch

# 这里加载的本地模型路径可以替换成 huggingface 上的模型路径
tokenizer = AutoTokenizer.from_pretrained("./gemma-3-1b-it")
model = Gemma3ForCausalLM.from_pretrained("./gemma-3-1b-it")

messages = [
    [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant."},]
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": "请用中文介绍一下你自己."},]
        },
    ],
]

inputs = tokenizer.apply_chat_template(
	messages,
	add_generation_prompt=True,
	tokenize=True,
	return_dict=True,
	return_tensors="pt",
).to(model.device)

with torch.inference_mode():
    outputs = model.generate(**inputs, max_new_tokens=512)

print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))