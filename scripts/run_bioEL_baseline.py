import json
import time
import argparse
import transformers
import torch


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

    pipeline = transformers.pipeline(
        "text-generation",
        model=model_name_or_path,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    data_list = load_dataset(args.infile)
    data_output = list()

    for idx, data in enumerate(data_list):
        start = time.time()
        messages = [
            {"role": "user", "content": "%s" % data['prompt']},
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
        response = outputs[0]["generated_text"][len(prompt):]

        print('Prompt %d/%d' % (idx+1, len(data_list)))
        print(prompt)
        print(">", outputs[0]["generated_text"][len(prompt):])
        print("\n==================================\n")
        num_gen_tokens = len(response.split())
        time_cost = time.time() - start
        response = response.replace('assistant\n\n', '')

        data_output.append({
            'prompt-id': idx,
            'label': data['label'],
            'generation': response,
            'tokens': num_gen_tokens,
            'timecost': '%.4f' % time_cost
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
