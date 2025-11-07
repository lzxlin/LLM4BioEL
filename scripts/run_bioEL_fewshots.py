import json
import time
import argparse
import transformers
import torch
import numpy as np


MODEL_MAP = {
    'llama2-7b': '../llm-weights/LLaMA-2-7b-chat-hf',
    'llama2-13b': '../llm-weights/LLaMA-2-13b-chat-hf',
    'llama3-8b': '../llm-weights/Llama-3-8B-Instruct-hf',
    'llama3-70b': '../llm-weights/Llama-3-70B-Instruct',
    'llama3-8b-med': '../llm-weights/Llama3-Med42-8B',
    'mistral-7b': '../llm-weights/Mistral-7B-Instruct-v0.3'
}
np.random.seed(42)


def load_dataset(infile):
    with open(infile, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def organize_prompts(input_prompt, recall_prompts, shot_num):
    # organize few-shot prompts
    few_shot_prompt = ''
    shot_prompt_list = recall_prompts[:shot_num]
    print('Few-shot = ', shot_num, len(shot_prompt_list))
    np.random.shuffle(shot_prompt_list)
    for shot_prompt in shot_prompt_list:
        few_shot_prompt += 'Question: ' + shot_prompt['prompt'] + '\n'
        few_shot_prompt += '==\n'
    few_shot_prompt += 'Question: ' + input_prompt + '\n'
    return few_shot_prompt


def main(args):

    if args.model not in MODEL_MAP:
        raise ValueError("Model not found in MODEL_MAP")

    model_name_or_path = MODEL_MAP[args.model]

    pipeline = transformers.pipeline(
        "text-generation",
        model=model_name_or_path,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    data_list = load_dataset(args.infile)
    data_output = list()
    start = time.time()

    for idx, data in enumerate(data_list):
        # organize few-shot prompts
        input_prompt = organize_prompts(
            data['prompt'], data['prompt_rec'], shot_num=10
        )

        messages = [
            {"role": "user", "content": "%s" % input_prompt},
        ]

        prompt = pipeline.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        stop_tokens = [
            pipeline.tokenizer.eos_token_id,
            pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>"),
        ]

        outputs = pipeline(
            prompt,
            max_new_tokens=128,
            eos_token_id=stop_tokens,
            pad_token_id=pipeline.tokenizer.eos_token_id,
            do_sample=False
        )

        print('Prompt %d/%d' % (idx+1, len(data_list)))
        print(data['prompt'])
        print(">", outputs[0]["generated_text"][len(prompt):])
        print("\n==================================\n")

        data_output.append({
            'prompt': data['prompt'],
            'label': data['label'],
            'generation': outputs[0]["generated_text"][len(prompt):]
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
