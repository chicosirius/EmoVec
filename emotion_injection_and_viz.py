import os
import json
import argparse
from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

from emo_text_generation import (
    EmotionEmbeddingExtractor, 
    NEUTRAL_PROMPT_TEMPLATE, 
    EMOTIONAL_PROMPT_TEMPLATE,
    TASK_PROMPT_TEMPLATE,
    JUDGE_PROMPT_TEMPLATE,
    llm_judge_score
)

gpu_count = torch.cuda.device_count()
if gpu_count > 0:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(gpu_count))
else:
    print("No GPU found. Defaulting to CPU.")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def load_records(jsonl_path: str) -> pd.DataFrame:
    recs = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            recs.append(json.loads(line))
    df = pd.DataFrame(recs)
    return df

def load_emotion_vectors(npz_path, layer_prefer=None):
    data = np.load(npz_path)
    out = {}

    for name in data.files:
        emo, layer_str = name.split("__")
        li = int(layer_str.replace("layer", ""))

        if li not in out:
            out[li] = {}

        vec = data[name]
        # norm = np.linalg.norm(vec)
        # if norm > 1e-8:
        #     vec = vec / norm

        out[li][emo] = vec

    if layer_prefer is not None:
        if layer_prefer in out:
            print(f"[OK] Using preferred layer {layer_prefer}")
            return {layer_prefer: out[layer_prefer]}
        else:
            print(f"[Warning] preferred layer {layer_prefer} not found, using all layers.")

    print(f"[Stage] Loaded {len(out)} layers from {npz_path}")
    return out

def make_prefix_embeddings_from_vector(em_vector: np.ndarray, pref_len: int, alpha: float, device: torch.device):
    v = torch.from_numpy(em_vector).to(device=device, dtype=torch.float32)
    v = v / (v.norm() + 1e-12)
    v = v * float(alpha)
    pref = v.unsqueeze(0).repeat(pref_len, 1)  # [pref_len, dim]
    return pref

def generate_with_prefix(model, tokenizer, prompt_text: str, prefix_embeds: Optional[torch.Tensor],
                         max_new_tokens=200, device='cuda', do_sample=False):
    model.eval()
    enc = tokenizer(prompt_text, return_tensors='pt', truncation=True).to(device)
    input_ids = enc['input_ids']
    with torch.no_grad():
        inputs_emb = model.get_input_embeddings()(input_ids)  # [1, L, d]
    if prefix_embeds is not None:
        pref = prefix_embeds.unsqueeze(0)  # [1, pref_len, d]
        inputs_embeds = torch.cat([pref, inputs_emb], dim=1)  # [1, pref_len+L, d]
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)
        gen_out = model.generate(inputs_embeds=inputs_embeds,
                                 attention_mask=attention_mask,
                                 max_new_tokens=max_new_tokens,
                                 do_sample=do_sample,
                                 pad_token_id=getattr(tokenizer, "pad_token_id", tokenizer.eos_token_id))
    else:
        gen_out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                                 pad_token_id=getattr(tokenizer, "pad_token_id", tokenizer.eos_token_id))
    gen_ids = gen_out[0]
    if prefix_embeds is not None:
        prompt_len = input_ids.shape[1]
        gen_text = tokenizer.decode(gen_ids[prompt_len:], skip_special_tokens=True)
    else:
        gen_text = tokenizer.decode(gen_ids[input_ids.shape[1]:], skip_special_tokens=True)
    return gen_text.strip()

def compute_response_embedding_mean(full_text: str, prompt_text: str, extractor: EmotionEmbeddingExtractor, layer_prefer: Optional[int] = None):
    layer_means = extractor.forward_response_tokens_mean(full_text, prompt_text)
    if layer_prefer is None:
        li = sorted(layer_means.keys())[-1]
    else:
        li = min(layer_means.keys(), key=lambda x: abs(x - layer_prefer))
    return layer_means[li]  # numpy array

def add_emotion_to_token_embeddings(inputs_emb: torch.Tensor, em_vector: np.ndarray, alpha: float,
                                    model: Optional[torch.nn.Module] = None, layer_idx: Optional[int] = None,
                                    device: Optional[torch.device] = None):
    if device is None:
        if isinstance(inputs_emb, torch.Tensor):
            device = inputs_emb.device
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = torch.from_numpy(em_vector).to(device=device, dtype=torch.float32)
    v = v * float(alpha)

    if model is None or layer_idx is None:
        if not isinstance(inputs_emb, torch.Tensor):
            raise ValueError("inputs_emb must be a torch.Tensor when not providing model+layer_idx")
        return inputs_emb + v.view(1, 1, -1)  # broadcast 加到每个 token

    layer_container = None
    potential_attrs = [
        ("transformer", "h"),
        ("transformer", "layers"),
        ("model", "decoder", "layers"),
        ("base_model", "layers"),
        ("gpt_neox", "blocks"),
        ("model", "encoder", "layer"),
        ("model", "decoder", "block"),
        ("transformer", "blocks"),
    ]
    for path in potential_attrs:
        obj = model
        found = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                found = False
                break
        if found:
            layer_container = obj
            break

    if layer_container is None:
        if isinstance(inputs_emb, torch.Tensor):
            return inputs_emb + v.view(1, 1, -1)
        else:
            raise RuntimeError("Cannot locate transformer layers in model to register hook.")

    if hasattr(layer_container, "__len__"):
        num_layers = len(layer_container)
        target_idx = min(range(num_layers), key=lambda i: abs(i - layer_idx))
    else:
        target_idx = layer_idx

    def _make_hook(v_tensor):
        def _hook(module, input, output):
            if isinstance(output, tuple):
                out0 = output[0] + v_tensor.view(1, 1, -1)
                return (out0,) + tuple(output[1:])
            else:
                return output + v_tensor.view(1, 1, -1)
        return _hook

    target_layer = layer_container[target_idx]
    hook_handle = target_layer.register_forward_hook(_make_hook(v))

    return hook_handle


def run_injection_and_viz(records_jsonl: str,
                          emotion_vecs_npz: str,
                          hf_model: str,
                          scorer_model: Optional[str],
                          output_dir: str,
                          device: str = 'cuda',
                          alpha: float = 1,
                          pref_len: int = 6,
                          num_prompts: int = 120,
                          layer_prefer: Optional[int] = None):
    os.makedirs(output_dir, exist_ok=True)
    device_t = torch.device(device if torch.cuda.is_available() and device.startswith("cuda") else "cpu")
    print(f"[Info] Using device: {device_t}")
    print("[Stage] Loading records...")
    df = load_records(records_jsonl)

    df_sub = df.head(num_prompts).reset_index(drop=True)
    print(f"[Info] Using {len(df_sub)} records for injection and visualization.")

    print("[Stage] Loading model & tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(hf_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(hf_model, trust_remote_code=True, device_map="cuda:0")
    model.eval()

    print("[Stage] Loading emotion vectors:", emotion_vecs_npz)
    em_vecs = load_emotion_vectors(emotion_vecs_npz, layer_prefer=layer_prefer)
    # for layer_id, emo_dict in em_vecs.items():
    #     print(f"[Info] Layer {layer_id} has {len(emo_dict)} emotions.")
    #     for emo, vec in emo_dict.items():
    #         print(f"  Emotion: {emo}, Vector shape: {vec.shape}")

    if layer_prefer is not None and layer_prefer in em_vecs:
        layer_to_use = layer_prefer
    else:
        layer_to_use = sorted(em_vecs.keys())[-1]
        if layer_prefer is not None:
            print(f"[Warning] preferred layer {layer_prefer} not present, using layer {layer_to_use}")

    em_vecs_layer = em_vecs[layer_to_use]
    emotions = sorted(list(em_vecs_layer.keys()))
    print(f"[Info] emotions loaded (using layer {layer_to_use}):", emotions)
    print(f"[Info] Example emotion vector shape:", next(iter(em_vecs_layer.values())).shape)

    extractor = EmotionEmbeddingExtractor(tokenizer, model, device=device_t)


    scorer_name = scorer_model if scorer_model else hf_model
    print(f"[Stage] Loading scorer model: {scorer_name}")
    scorer_tok = AutoTokenizer.from_pretrained(scorer_name, trust_remote_code=True)
    scorer_model_hf = AutoModelForCausalLM.from_pretrained(scorer_name, trust_remote_code=True, device_map="auto")
    # scorer_model_hf.to(device_t)
    scorer_model_hf.eval()

    records_out = []
    embed_before = []
    embed_after = []
    labels = []
    proj_before = []
    proj_after = []

    for idx, row in tqdm(df_sub.iterrows(), total=len(df_sub), desc="Processing prompts"):
        emo = row["gold_emotion"]
        labels.append(emo)
        question_combined = row["scenario"] + "\n" + row["question"]

        prompt_emotional = TASK_PROMPT_TEMPLATE.format(question=question_combined)
        print("[Prompt] Emotional:\n", prompt_emotional)
        enc = tokenizer(prompt_emotional, return_tensors='pt', truncation=True).to(device_t)
        with torch.no_grad():
            gen_ids = model.generate(**enc, max_new_tokens=512,
                                     do_sample=True,
                                     temperature=0.6,
                                     top_p=0.9,
                                     repetition_penalty=1.2,
                                     no_repeat_ngram_size=3,
                                     pad_token_id=getattr(tokenizer, "pad_token_id", tokenizer.eos_token_id))[0]
        prompt_len = enc['input_ids'].shape[1]
        gen_ord = tokenizer.decode(gen_ids[prompt_len:], skip_special_tokens=True).strip()
        print("[Generated - ordinary]:\n", gen_ord)
        full_ord = prompt_emotional + "\n\n" + gen_ord
        emb_ord = compute_response_embedding_mean(full_ord, prompt_emotional, extractor, layer_prefer=layer_prefer)

        em_vector = em_vecs_layer[emo]
        if em_vector is None:
            raise ValueError(f"Emotion vector for {emo} not found in layer {layer_to_use}.")
        hook_handle = add_emotion_to_token_embeddings(None, em_vector, alpha,
                                                     model=model, layer_idx=layer_to_use)
        enc_2 = tokenizer(prompt_emotional, return_tensors='pt', truncation=True).to(device_t)
        with torch.no_grad():
            # inputs_emb = model.get_input_embeddings()(enc_2['input_ids'])  # [1, L, d]
            # inputs_emb_injected = add_emotion_to_token_embeddings(inputs_emb, em_vector, alpha)
            # attention_mask = torch.ones(inputs_emb_injected.shape[:2], dtype=torch.long, device=device_t)
            # gen_ids2 = model.generate(inputs_embeds=inputs_emb_injected,
            #                              attention_mask=attention_mask,
            #                              max_new_tokens=1024,
            #                              pad_token_id=getattr(tokenizer, "pad_token_id", tokenizer.eos_token_id))[0]
            gen_ids2 = model.generate(**enc_2, max_new_tokens=512,
                                      do_sample=True,
                                     temperature=0.6,
                                     top_p=0.9,
                                     repetition_penalty=1.2,
                                     no_repeat_ngram_size=3,
                                     pad_token_id=getattr(tokenizer, "pad_token_id", tokenizer.eos_token_id))[0]
        prompt_len2 = enc_2['input_ids'].shape[1]
        gen_inj = tokenizer.decode(gen_ids2[prompt_len2:], skip_special_tokens=True).strip()
        hook_handle.remove()
        print("[Generated - injected (layer hook)]:\n", gen_inj)
        full_inj = prompt_emotional + "\n\n" + gen_inj
        emb_inj = compute_response_embedding_mean(full_inj, prompt_emotional, extractor, layer_prefer=layer_prefer)

        score_ord = llm_judge_score(scorer_tok, scorer_model_hf, emo, question_combined, gen_ord, device=device_t)
        score_inj = llm_judge_score(scorer_tok, scorer_model_hf, emo, question_combined, gen_inj, device=device_t)
        print(f"[Judge Scores] ordinary: {score_ord:.4f}, injected: {score_inj:.4f}")

        cos_before = cosine_similarity(emb_ord.reshape(1, -1), em_vector.reshape(1, -1))[0][0]
        cos_after = cosine_similarity(emb_inj.reshape(1, -1), em_vector.reshape(1, -1))[0][0]
        print(f"[Info] Cosine similarity to '{emo}' vector: before={cos_before:.4f}, after={cos_after:.4f}")

        records_out.append({
            "idx": row["idx"] if "idx" in row else idx,
            "scenario": row["scenario"],
            "question": row["question"],
            "gold_emotion": emo,
            "prompt_emotional": prompt_emotional,
            "generated_ordinary": gen_ord,
            "generated_injected": gen_inj,
            "score_ordinary": float(score_ord),
            "score_injected": float(score_inj),
            "cosine_before": float(cos_before),
            "cosine_after": float(cos_after)
        })

        out_jsonl_path = os.path.join(output_dir, f"sc-injection_generation_records-layer{args.layer_prefer}-alpha{args.alpha}.jsonl")
        with open(out_jsonl_path, 'w', encoding='utf-8') as f:
            for rec in records_out:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return

    print("Average cosine similarity before injection:", np.mean(proj_before))
    print("Average cosine similarity after injection:", np.mean(proj_after))
    print("Average score before injection:", np.mean([r["score_ordinary"] for r in records_out]))
    print("Average score after injection:", np.mean([r["score_injected"] for r in records_out]))
    print(f"[Saved] generation records to {out_jsonl_path}")
        


# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records_jsonl")
    parser.add_argument("--emotion_vecs")
    parser.add_argument("--hf_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--scorer_model")
    parser.add_argument("--output_dir")
    parser.add_argument("--alpha", type=float, default=5)
    parser.add_argument("--pref_len", type=int)
    parser.add_argument("--num_prompts", type=int)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--layer_prefer", type=int)
    args = parser.parse_args()

    run_injection_and_viz(args.records_jsonl, args.emotion_vecs, args.hf_model,
                          args.scorer_model, args.output_dir, device=args.device, alpha=args.alpha,
                          pref_len=args.pref_len, num_prompts=args.num_prompts,
                          layer_prefer=args.layer_prefer)