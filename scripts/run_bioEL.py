import time
import json
import torch
import argparse
import numpy as np
from transformers import LlamaForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer
from logits_processor import RestrictiveTokensLogitsProcessor
from logits_processor import DynamicRestrictiveTokensLogitsProcessor
from logits_processor import DynamicDistributionRestrictiveTokensLogitsProcessor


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


def encode_stop_seq(tokenizer, stop_seq):
    stop_seq_token_id = tokenizer.encode(stop_seq, add_special_tokens=False)
    assert len(stop_seq_token_id) == 1
    return stop_seq_token_id[-1]


def pad_contained_labels_with_stop_seq(tokenizer, labels_tokens, labels_tokens_array, stop_sequence):
    """
    In case we have two labels, where one label contains the other label (for example: "A" and "A B") we need
    to allow the restrictive decoding to produce the output "A". We support it by adding "\n" to the shorter label.
    """
    stop_seq_token_id = encode_stop_seq(tokenizer, stop_sequence)
    for i, tokens in enumerate(labels_tokens):
        labels_with_shared_beginnings = np.sum(
            np.all(labels_tokens_array[:, :len(tokens)] == np.array(tokens), axis=1))
        if labels_with_shared_beginnings > 1:
            labels_tokens_array[i, len(tokens)] = stop_seq_token_id
    return labels_tokens_array


def initialize_labels_and_logit_processor(tokenizer, labels, label_score_map, args):
    print('Provided labels Length = ', len(labels))
    labels_tokens = [
        tokenizer.encode(f' {label.lstrip()}', add_special_tokens=False)
        for label in labels
    ]
    pad = len(max(labels_tokens, key=len))
    labels_tokens_array = np.array([
        i + [tokenizer.eos_token_id] * (pad - len(i)) for i in labels_tokens
    ])
    if 'llama2' in args.model or 'mistral' in args.model:
        stop_sequence = '</s>'
    else:
        stop_sequence = '\n'
    labels_tokens_array = pad_contained_labels_with_stop_seq(
        tokenizer, labels_tokens, labels_tokens_array, stop_sequence
    )
    # add dynamic logits bias
    logits_bias_map = dict()
    for t in range(labels_tokens_array.shape[1]):
        # time step t
        logits_bias_map[t] = dict()
        # token idx i
        for i, label in enumerate(labels):
            token_id = labels_tokens_array[i, t]
            # get max score if exists
            if logits_bias_map[t].__contains__(token_id):
                logits_bias_map[t][token_id] = max(
                    logits_bias_map[t][token_id], label_score_map[label]
                )
            else:
                logits_bias_map[t][token_id] = label_score_map[label] * (args.logits_bias_base / 2)

    if args.use_dynamics == 2:
        return DynamicDistributionRestrictiveTokensLogitsProcessor(
            restrictive_token_ids=labels_tokens_array,
            eos_token_id=tokenizer.eos_token_id,
            logits_bias_map=logits_bias_map,
            logits_bias_base=args.logits_bias_base,
            skip_contrast=args.skip_contrast,
            fixed_alpha=args.fixed_alpha
        )
    elif args.use_dynamics == 1:
        return DynamicRestrictiveTokensLogitsProcessor(
            restrictive_token_ids=labels_tokens_array,
            eos_token_id=tokenizer.eos_token_id,
            logits_bias_map=logits_bias_map,
            logits_bias_base=args.logits_bias_base
        )
    else:
        return RestrictiveTokensLogitsProcessor(
            restrictive_token_ids=labels_tokens_array,
            eos_token_id=tokenizer.eos_token_id,
            logits_bias=args.logits_bias_base
        )


def organize_prompts(input_prompt, recall_prompts, shot_num):
    # organize few-shot prompts
    few_shot_prompt = ''
    shot_prompt_list = recall_prompts[:shot_num]
    print('Few-shot = ', shot_num, len(shot_prompt_list))
    np.random.shuffle(shot_prompt_list)
    for shot_prompt in shot_prompt_list:
        few_shot_prompt += 'Question: ' + shot_prompt['prompt'] + '\n'
        few_shot_prompt += 'Answer: ' + shot_prompt['label'].split(' is, ')[1][:-1] + '\n'
        few_shot_prompt += '==\n'
    few_shot_prompt += 'Question: ' + input_prompt + '\n'
    few_shot_prompt += 'Answer: '
    return few_shot_prompt


def main(args):

    if args.model not in MODEL_MAP:
        raise ValueError("Model not found in MODEL_MAP")

    model_name_or_path = MODEL_MAP[args.model]

    if 'llama2' in args.model:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        model = LlamaForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
        model.to(DEVICE)
    elif 'llama3-70b' in args.model:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='auto'
        )
    elif 'llama3' in args.model or 'mistral' in args.model:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='auto'
        )
    else:
        raise ValueError("Model not found in MODEL_MAP")

    model.eval()

    np.random.seed(args.random_seed)
    data_list = load_dataset(args.dataset)
    data_output = list()

    for idx, data in enumerate(data_list):

        # organize few-shot prompts
        input_prompt = organize_prompts(
            data['prompt'], data['prompt_rec'], shot_num=args.n_shots
        )
        inputs = tokenizer(input_prompt, return_tensors='pt')
        label_score_map = {
            x[0]: x[1] for x in data['label_rec'][:args.n_labels]
        }
        label_rec = list(label_score_map.keys())
        # shuffle label_rec
        np.random.shuffle(label_rec)

        # initialize logit processor
        logit_processor = initialize_labels_and_logit_processor(tokenizer, label_rec, label_score_map, args)
        kwargs = dict()
        logit_processor.update_new_prompt_length_to_skip(inputs['input_ids'].shape[1])
        kwargs['logits_processor'] = [logit_processor]
        print('Logit Processor %s Initialized' % logit_processor.__class__.__name__)
        start = time.time()

        # greedy decoding
        try:
            output = model.generate(
                input_ids = inputs['input_ids'].to(DEVICE),
                attention_mask = inputs['attention_mask'].to(DEVICE),
                max_new_tokens=128,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                do_sample=False,
                **kwargs
            )
            response = tokenizer.decode(output[0], skip_special_tokens=True)
            response = response.split('==\n')[-1].split('Answer: ')[1]
            num_gen_tokens = len(output[0].tolist()[inputs['input_ids'].shape[1]:])

            print('Prompt %d/%d' % (idx+1, len(data_list)))
            print(data['prompt'])
            print(">", response)
            print("\n==================================\n")
        except Exception as e:
            print('Error in Prompt %d/%d' % (idx+1, len(data_list)))
            print(data['prompt'])
            print(e)
            response = ''
            num_gen_tokens = 0

        time_cost = time.time() - start

        data_output.append({
            'prompt-id': idx,
            'label': data['label'],
            'generation': response,
            'tokens': num_gen_tokens,
            'timecost': '%.4f' % time_cost
        })

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump({
            'time-cost': '%.4f' % (time.time() - start),
            'data': data_output
        }, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--model', type=str)
    parser.add_argument('--output', type=str)
    parser.add_argument('--n_labels', type=int, default=5)
    parser.add_argument('--label_threshold', type=float, default=0.99)
    parser.add_argument('--n_shots', type=int, default=10)
    parser.add_argument('--shuffle_prompts', type=str, default='random')
    parser.add_argument('--random_seed', type=int, default=10)
    parser.add_argument('--logits_bias_base', type=float, default=100.0)
    parser.add_argument('--use_dynamics', type=int, default=2)
    parser.add_argument('--skip_contrast', type=int, default=0)
    parser.add_argument('--fixed_alpha', type=float, default=-1.0)
    args = parser.parse_args()
    main(args)
