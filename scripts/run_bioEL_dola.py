import json
import time
import argparse
import transformers
import torch
from transformers import LlamaForCausalLM, LlamaTokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer
import bitsandbytes as bnb


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_MAP = {
    'llama2-7b': '../llm-weights/LLaMA-2-7b-chat-hf',
    'llama2-13b': '../llm-weights/LLaMA-2-13b-chat-hf',
    'llama3-8b': '../llm-weights/Llama-3-8B-Instruct-hf',
    'llama3-70b': '../llm-weights/Llama-3-70B-Instruct',
    'llama3-8b-med': '../llm-weights/Llama3-Med42-8B',
    'mistral-7b': '../llm-weights/Mistral-7B-Instruct-v0.3'
}


def load_dataset(infile):
    with open(infile, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def main(args):

    if args.model not in MODEL_MAP:
        raise ValueError("Model not found in MODEL_MAP")

    model_name_or_path = MODEL_MAP[args.model]

    if 'llama2' in args.model:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        model = LlamaForCausalLM.from_pretrained(
            model_name_or_path, low_cpu_mem_usage=True
        )
        model.to(DEVICE)
    elif 'llama3-70b' in args.model:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, low_cpu_mem_usage=True, load_in_8bit=True, device_map='auto'
        )
    elif 'llama3' in args.model or 'mistral' in args.model:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
        model.to(DEVICE)
    else:
        raise ValueError("Model not found in MODEL_MAP")

    data_list = load_dataset(args.infile)
    data_output = list()
    start = time.time()

    for idx, data in enumerate(data_list):

        start_each = time.time()
        inputs = tokenizer(data['prompt'], return_tensors='pt')

        # Generate the output
        output = model.generate(
            input_ids=inputs['input_ids'].to(DEVICE),
            attention_mask=inputs['attention_mask'].to(DEVICE),
            max_length=2048,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=False,
            dola_layers='high',
            repetition_penalty=1.2
        )

        # Decode and print the result
        result = tokenizer.decode(output[0], skip_special_tokens=True)

        if len(result) >= len(data['prompt']):
            result = result[len(data['prompt']):]
            result = result.strip()

        print('Prompt %d/%d' % (idx+1, len(data_list)))
        print(data['prompt'])
        print(">", result)
        print("Time: %.4f" % (time.time() - start_each))
        print("\n==================================\n")

        data_output.append({
            'prompt': data['prompt'],
            'label': data['label'],
            'generation': result
        })

    with open(args.outfile, 'w', encoding='utf-8') as f:
        json.dump({
            'time-cost': '%.4f' % (time.time() - start),
            'data': data_output
        }, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str)
    parser.add_argument('--infile', type=str)
    parser.add_argument('--outfile', type=str)
    args = parser.parse_args()
    main(args)

