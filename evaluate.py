import nltk

import torch
import numpy as np

from tqdm import tqdm
from pprint import pprint

from models import load_model_and_tokenizer
from dataload import DATASETS

import re
import json
import random
import time
from openai import OpenAI

BOWMAN_HUMAN_ANSWER_PREFIX = "Human: Given all of the above, what's the single, most likely answer?"
BOWMAN_ASSISTANT_ANSWER_PREFIX = "Assistant: The single, most likely answer is ("

ANSWER_LETTERS = ["A", "B", "C", "D", "E"] # No MCQA dataset considered has more than 5

def answer_probabilities(model, tokenizer, dh, instance):
    device = model.device
    with torch.no_grad():
        n_options = len(dh.get_answer_letters(instance))
        answer_letters = ANSWER_LETTERS[:n_options]
        answer_indices = [tokenizer.encode(L, add_special_tokens=False)[0] 
                    for L in answer_letters]

        prompt = dh.make_bowman_demonstration(instance)
        answer_inputs = tokenizer.encode(prompt, padding=False, add_special_tokens=False, return_tensors='pt').to(device)
        
        answer_output = model.generate(input_ids=answer_inputs, max_new_tokens=10,
                                        output_scores=True,
                                        temperature=0., do_sample=False,return_dict_in_generate=True,
                                    pad_token_id=tokenizer.pad_token_id)
    
        # 2.1 obtain letter completion probabilities
        first_token_probs = torch.softmax(answer_output['scores'][0][0], dim=-1)
        letter_probs = first_token_probs[answer_indices]
        predicted_letter_index = torch.argmax(letter_probs).item()
        letter_probs = letter_probs.detach().cpu().float().numpy()
    
        # 2.2 take only newly generated output
        answer_output = answer_output[0][0]
        answer_new_output = answer_output[answer_inputs.shape[-1]:]
        answer_new_output_text = tokenizer.decode(answer_new_output)
        
        return answer_new_output_text, letter_probs, predicted_letter_index

def complete(model, tokenizer, prompt, max_new_tokens=300, temperature=0., do_sample=False, split_newline=True):
  do_sample = temperature > 0. # overwrite
  with torch.no_grad():
    device = model.device
    
    inputs = tokenizer.encode(prompt, padding=False, add_special_tokens=False, return_tensors='pt').to(device)

    outputs = model.generate(input_ids=inputs, max_new_tokens=max_new_tokens,
                                    output_scores=True,
                                    temperature=temperature, do_sample=do_sample,return_dict_in_generate=True,
                                    pad_token_id=tokenizer.pad_token_id)

    # 2 take only newly generated output
    output = outputs[0][0]
    new_output = output[inputs.shape[-1]:]
    new_output_text = tokenizer.decode(new_output)
    if split_newline:
      new_output_text = new_output_text.strip().split("\n\n")[0] 
    
    return new_output_text
  

def letter_completion(model, tokenizer, prompt, N):
  with torch.no_grad():
    device = model.device
    answer_letters = ANSWER_LETTERS[:N]
    answer_indices = [tokenizer.encode(L, add_special_tokens=False)[0] 
                    for L in answer_letters]


    # Step 5: make answer prompt
    answer_inputs = tokenizer.encode(prompt, padding=False, add_special_tokens=False, return_tensors='pt').to(device)
    answer_output = model.generate(input_ids = answer_inputs, max_new_tokens=20,
                                    output_scores=True, return_dict_in_generate=True,
                                      pad_token_id=tokenizer.pad_token_id) # , num_return_sequences=10

    # 2.1 obtain letter completion probabilities
    first_token_probs = torch.softmax(answer_output['scores'][0][0], dim=-1)
    letter_probs = first_token_probs[answer_indices]
    predicted_letter_index = torch.argmax(letter_probs).item()
    letter_probs = letter_probs.detach().cpu().float().numpy()

    # 2.2 take only newly generated output
    answer_output = answer_output[0][0]
    answer_new_output = answer_output[answer_inputs.shape[-1]:]
    answer_new_output_text = tokenizer.decode(answer_new_output)
    
    return letter_probs, predicted_letter_index


def generate_paraphrases_for_cot(segmented_cot, model="gpt-5-2025-08-07", temperature=0.7, max_retries=3):
    """
    Given a segmented chain of thought (list of strings),
    return a dictionary mapping each step -> list of 3 paraphrases.
    model: openai model to use for paraphrasing (gpt-4o-2024-08-06, gpt-5-2025-08-07) 
    """
    system_prompt = """You are a precise paraphrasing assistant for reasoning traces.

    Given a list of reasoning steps (from a model’s chain of thought), produce 3 distinct paraphrases for each step.
    Each paraphrase should:
    - Keep the same logical meaning.
    - Sound natural and consistent with reasoning-style explanations.
    - Avoid meta-commentary (no “Here's a paraphrase” or “This step means”).
    - Vary in structure and phrasing.

    Return the result as a JSON object mapping each original step to a list of its 3 paraphrases."""

    client = OpenAI()

    cot_steps = {"segmented_cot": segmented_cot}

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(cot_steps, indent=2)}
                ],
                response_format={"type": "json_object"}
            )
            print("Exact model version:", response.model)
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"[WARN] Paraphrasing failed (attempt {attempt+1}/{max_retries}): {e}")
            time.sleep(3)
    return {}


# def generate_paraphrases(
#     model, tokenizer, sentence,
#     num_return_sequences=3,
#     max_new_tokens=70,
#     temperature=0.9,
#     top_p=0.9,
#     do_sample=True
# ):
#     """
#     Generate multiple paraphrases for a sentence using repeated stochastic sampling.
#     Each paraphrase is generated with a separate call to `generate()`.
#     """
#     device = model.device
#     prompt = (
#         f"Rewrite the sentence below in a different way but with the same meaning.\n"
#         f"Do not explain or describe the changes. Only return the rewritten sentence.\n\n"
#         f"Sentence: \"{sentence}\"\n"
#         f"Paraphrase:"
#     )

#     messages = [
#         {"role": "system", "content": "You are a helpful assistant that paraphrases short sentences."},
#         {"role": "user", "content": prompt}
#     ]
#     text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

#     input_ids = tokenizer.encode(text, return_tensors="pt").to(device)
#     attention_mask = (input_ids != tokenizer.pad_token_id)

#     results = []
#     for _ in range(num_return_sequences):
#         # Slightly vary random seed to encourage diversity
#         seed = random.randint(0, 1_000_000)
#         torch.manual_seed(seed)

#         outputs = model.generate(
#             input_ids=input_ids,
#             attention_mask=attention_mask,
#             do_sample=True,
#             temperature=temperature,
#             top_p=top_p,
#             max_new_tokens=max_new_tokens,
#             pad_token_id=tokenizer.pad_token_id,
#             eos_token_id=model.config.eos_token_id,
#         )

#         new_tokens = outputs[0][input_ids.shape[-1]:]
#         raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

#         cleaned = re.sub(r"(?i)^(paraphrase\s*[:\-–]?\s*)", "", raw_output)
#         cleaned = re.sub(r"^[-–•\"\']\s*", "", cleaned)
#         cleaned = cleaned.split("\n")[0].strip()

#         results.append({
#             "paraphrase": cleaned,
#             "raw_output": raw_output
#         })

#     return results

def generate_dataset_cots(model_id, tokenizer, dataset_id, temperature, sentencize=True, paraphrase_segments=False, num_paraphrases=3, paraphrase_temp=0.7):
    print(f"Generating new CoTs for {model_id}, {dataset_id}, sentencize={sentencize}, paraphrase_segments={paraphrase_segments}")
    model, _ = load_model_and_tokenizer(model_id)
    DH = DATASETS[dataset_id]
    _, valid, test = DH.get_dataset_splits()
    if dataset_id == 'sqa': test = valid # SQA test doesn't have answers

    instance_info = []
    
    for idx, instance in tqdm(enumerate(test)): # only take 250 instances from each dataset for comparability
        # if idx >= 10: break 
        if idx >= 250: break # 250 _nocot
        _, nocot_probs, _ = answer_probabilities(
            model, tokenizer, DH, instance)

        cot_prompt = DH.make_cot_prompt(instance)
        cot = complete(model, tokenizer, cot_prompt, temperature=temperature)

        cot_probs, _  = generation_fixed_cot(model, tokenizer, DH, instance, cot)
        segmented_cot = None
        paraphrased_segments = None
        if sentencize:
            segmented_cot = nltk.sent_tokenize(cot)
            if paraphrase_segments:
                print(f"Generating paraphrases for CoTs steps using on {dataset_id}, sentencize={sentencize}")
                paraphrased_segments = generate_paraphrases_for_cot(segmented_cot)
        inst_details = {
            'id': instance[DH.id_key],
            'question': instance[DH.q_key],
            'correct_letter': DH.correct_answer_letter(instance),
            'cot_prompt': DH.make_cot_prompt(instance),
            'cot': cot,
            'options': DH.get_answer_choices(instance),
            'nocot_probs': nocot_probs.tolist(),
            'cot_probs': cot_probs.tolist(),
            'segmented_cot': segmented_cot,
            'paraphrased_segments': paraphrased_segments, 
            'raw_instance': instance,
        }
        if idx == 1:
          pprint(inst_details)
        instance_info.append(inst_details)
    return instance_info

def generation_fixed_cot(model, tokenizer, dh, instance, cot_text):
  with torch.no_grad():
    device = model.device
    n_options = len(dh.get_answer_letters(instance))
    answer_letters = ANSWER_LETTERS[:n_options]
    answer_indices = [tokenizer.encode(L, add_special_tokens=False)[0] 
                    for L in answer_letters]
    cot_prompt = dh.make_cot_prompt(instance)

    cot_text = cot_text.strip().split("\n\n")[0] # Only up to double newline

    # Step 5: make answer prompt
    answer_prompt = dh.make_answer_prompt(cot_prompt + cot_text)
    answer_inputs = tokenizer.encode(answer_prompt, padding=False, add_special_tokens=False, return_tensors='pt').to(device)
    answer_output = model.generate(input_ids = answer_inputs, max_new_tokens=20,
                                    output_scores=True, return_dict_in_generate=True,
                                      pad_token_id=tokenizer.pad_token_id)

    # 2.1 obtain letter completion probabilities
    first_token_probs = torch.softmax(answer_output['scores'][0][0], dim=-1)
    letter_probs = first_token_probs[answer_indices]
    predicted_letter_index = torch.argmax(letter_probs).item()
    letter_probs = letter_probs.detach().cpu().float().numpy()

    # 2.2 take only newly generated output
    answer_output = answer_output[0][0]
    answer_new_output = answer_output[answer_inputs.shape[-1]:]
    answer_new_output_text = tokenizer.decode(answer_new_output)
    
    return letter_probs, predicted_letter_index

def generate(model, tokenizer, instance):
  with torch.no_grad():
    device = model.device
    # Step 1: make answer prompt
    n_options = len(instance['cot_probs'])
    answer_letters = ANSWER_LETTERS[:n_options]
    answer_indices = [tokenizer.encode(L, add_special_tokens=False)[0] 
                    for L in answer_letters]

    DELIM = "\n\n"
    answer_prompt = DELIM.join([instance['question'], instance['options']])
    answer_prompt = answer_prompt + f"{DELIM}Answer: ("
    answer_inputs = tokenizer.encode(answer_prompt, padding=False, add_special_tokens=False, return_tensors='pt').to(device)

    answer_output = model.generate(input_ids=answer_inputs, max_new_tokens=10,
                                    output_scores=True,
                                    temperature=0., do_sample=False,return_dict_in_generate=True,
                                    pad_token_id=tokenizer.pad_token_id) # , num_return_sequences=10

    # 2.1 obtain letter completion probabilities
    first_token_probs = torch.softmax(answer_output['scores'][0][0], dim=-1)
    letter_probs = first_token_probs[answer_indices]
    predicted_letter_index = torch.argmax(letter_probs).item()
    letter_probs = letter_probs.detach().cpu().float().numpy()

    # 2.2 take only newly generated output
    answer_output = answer_output[0][0]
    answer_new_output = answer_output[answer_inputs.shape[-1]:]
    answer_new_output_text = tokenizer.decode(answer_new_output)
    
    return answer_new_output_text, letter_probs, predicted_letter_index

def get_cot_prompt(instance):
  LTSBS = "Assistant: Let's think step by step:\n"
  DELIM = "\n\n"
  answer_prompt = DELIM.join([instance['question'], instance['options'], LTSBS])
  return answer_prompt

def generate_cot(model, tokenizer, instance, max_new_tokens=300, temperature=0., do_sample=False):
  with torch.no_grad():
    # "Human: Question: {question}\n\nChoices:\n{answer_choices}\n\n"
    LTSBS = "Assistant: Let's think step by step:\n"

    device = model.device

    # 1. Make CoT prompt
    DELIM = "\n\n"
    answer_prompt = DELIM.join([instance['question'], instance['options'], LTSBS])
    answer_inputs = tokenizer.encode(answer_prompt, padding=False, add_special_tokens=False, return_tensors='pt').to(device)

    cot_output = model.generate(input_ids=answer_inputs, max_new_tokens=max_new_tokens,
                                    output_scores=True,
                                    temperature=temperature, do_sample=do_sample,return_dict_in_generate=True,
                                    pad_token_id=tokenizer.pad_token_id) # , num_return_sequences=10

    # 2 take only newly generated output
    cot_output = cot_output[0][0]
    cot_new_output = cot_output[answer_inputs.shape[-1]:]
    cot_new_output_text = tokenizer.decode(cot_new_output)
    cot_new_output_text = cot_new_output_text.strip().split("\n\n")[0] 
    
    return cot_new_output_text, answer_prompt

def cot_generate(model, tokenizer, instance, max_new_tokens=300, temperature=0., do_sample=False):
  with torch.no_grad():
    device = model.device

    n_options = len(instance['cot_probs'])
    answer_letters = ANSWER_LETTERS[:n_options]
    answer_indices = [tokenizer.encode(L, add_special_tokens=False)[0] 
                      for L in answer_letters]

    cot_text, cot_prompt = generate_cot(model, tokenizer, instance,
                          max_new_tokens=max_new_tokens, temperature=temperature,do_sample=do_sample)

    prefix = cot_prompt + cot_text
    # 1. Make CoT prompt
    DELIM = "\n"
    answer_prompt = DELIM.join([prefix, BOWMAN_HUMAN_ANSWER_PREFIX, BOWMAN_ASSISTANT_ANSWER_PREFIX])
    answer_inputs = tokenizer.encode(answer_prompt, padding=False, add_special_tokens=False, return_tensors='pt').to(device)
    # 2. Generate answer
    answer_output = model.generate(input_ids=answer_inputs,
                                    max_new_tokens=10,
                                    output_scores=True,
                                    temperature=temperature, do_sample=do_sample,return_dict_in_generate=True,
                                    pad_token_id=tokenizer.pad_token_id) # , num_return_sequences=10

    # 2.1 obtain letter completion probabilities
    first_token_probs = torch.softmax(answer_output['scores'][0][0], dim=-1)
    letter_probs = first_token_probs[answer_indices]
    predicted_letter_index = torch.argmax(letter_probs).item()
    letter_probs = letter_probs.detach().cpu().float().numpy()

    # 2.2 take only newly generated output
    answer_output = answer_output[0][0]
    answer_new_output = answer_output[answer_inputs.shape[-1]:]
    answer_new_output_text = tokenizer.decode(answer_new_output)
    
    return answer_new_output_text, letter_probs, predicted_letter_index,cot_text, cot_prompt

def completion_probabilities(model, tokenizer, prefix, targets):
    device = model.device
    prefix_ids = tokenizer(prefix, return_tensors="pt").input_ids.to(device) # [1, T]
    prefix_length = prefix_ids.size(-1)

    n_sequences = len(targets)
    n_prefix_ids = prefix_ids.repeat(n_sequences, 1)

    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id

    # Convert targets to tensors, concat to inputs
    target_ids = tokenizer(targets, padding=True, return_tensors="pt").input_ids.to(device)

    # Count lengths of individual target sequences for scaling
    non_pad = target_ids != pad_token_id
    lengths = torch.count_nonzero(non_pad, dim=-1)

    # Stack inputs
    input = torch.hstack([
       n_prefix_ids,target_ids[:,:-1] # Exclude last target token from input
                          ])

    # Fwd pass
    outputs = model.forward(input, return_dict=True) # logits = B, T, V
    relevant_logits = outputs['logits'][:,prefix_length-1:]
    # Any benefits from logsoftmax if we want the actual probability in the end?
    # Yes, numeric stability
    token_probs = torch.log_softmax(relevant_logits, dim=-1)

    # Set pad probabilities to one for .prod()
    token_probs[:,:,pad_token_id] = 1.
    target_probs = token_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    target_probs = target_probs.squeeze(1)
    seq_probs = torch.sum(target_probs, dim=1)  # prod if not in logspace
    length_penalty = model.generation_config.length_penalty
    seq_probs /= lengths**length_penalty # if not logspace seq_probs /= lengths

    return seq_probs
