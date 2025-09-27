"""
Full Benchmark: PyTorch FP32, OpenVINO INT8, ONNX Runtime INT8 (dynamic)
for embeddings with semantic similarity precision check
"""

import random, string, time
import numpy as np
from tqdm import tqdm
import torch
from numpy.linalg import norm
from scipy.stats import spearmanr

from transformers import AutoModel, AutoTokenizer
from optimum.intel.openvino import OVModelForFeatureExtraction
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

# ----------------- CONFIG -----------------
MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OPENVINO_DIR = "openvino-paraphrase-int8"  # assume already exported
ONNX_DIR = "onnx-paraphrase"
N_SENTENCES = 1000
WORDS_PER_SENT = (10, 15)
BATCH_SIZE = 16
SEED = 42
# ------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ----------------- Helper functions -----------------
def random_sentence():
    length = random.randint(*WORDS_PER_SENT)
    return " ".join(
        "".join(random.choices(string.ascii_lowercase, k=random.randint(3,8)))
        for _ in range(length)
    )

def batch_encode(sentences, tokenizer, batch_size=BATCH_SIZE):
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i+batch_size]
        yield tokenizer(batch, return_tensors="pt", padding=True, truncation=True)

def get_embedding(model, tokenizer, sentence):
    inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True)
    if hasattr(model, "forward"):
        # PyTorch or OpenVINO wrapper
        with torch.no_grad():
            emb = model(**inputs).last_hidden_state.mean(dim=1).cpu().numpy()
    else:
        # ONNX Runtime session
        ort_inputs = {k: v.cpu().numpy() for k, v in inputs.items()}
        emb = model.run(None, ort_inputs)[0].mean(axis=1)
    return emb.flatten()

def cosine_sim(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))

# ----------------- Generate random sentences -----------------
sentences = [random_sentence() for _ in range(N_SENTENCES)]

# ----------------- Load tokenizer -----------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# ----------------- PyTorch FP32 -----------------
print("Running PyTorch FP32 benchmark...")
pt_model = AutoModel.from_pretrained(MODEL_ID)
pt_model.eval()
pt_embeddings = []

start = time.perf_counter()
for batch in tqdm(batch_encode(sentences, tokenizer), desc="PyTorch"):
    with torch.no_grad():
        emb = pt_model(**batch).last_hidden_state.mean(dim=1)
        pt_embeddings.append(emb.cpu().numpy())
pt_time = time.perf_counter() - start
pt_embeddings = np.vstack(pt_embeddings)
print(f"PyTorch FP32: total {pt_time:.2f}s, avg {pt_time/N_SENTENCES*1000:.2f} ms/sentence\n")

# ----------------- OpenVINO INT8 -----------------
print("Running OpenVINO INT8 benchmark...")
ov_model = OVModelForFeatureExtraction.from_pretrained(OPENVINO_DIR)
ov_embeddings = []

start = time.perf_counter()
for batch in tqdm(batch_encode(sentences, tokenizer), desc="OpenVINO"):
    emb = ov_model(**batch).last_hidden_state.mean(dim=1).numpy()
    ov_embeddings.append(emb)
ov_time = time.perf_counter() - start
ov_embeddings = np.vstack(ov_embeddings)
print(f"OpenVINO INT8: total {ov_time:.2f}s, avg {ov_time/N_SENTENCES*1000:.2f} ms/sentence\n")

# ----------------- ONNX Runtime -----------------
print("Running ONNX Runtime FP32 / INT8 benchmark...")
# Exported ONNX FP32 model path
onnx_model_fp32 = f"{ONNX_DIR}/model.onnx"
onnx_model_int8 = f"{ONNX_DIR}/model-int8.onnx"

# Quantize dynamic to INT8 if not exists
import os
if not os.path.exists(onnx_model_int8):
    print("Quantizing ONNX model to INT8...")
    quantize_dynamic(
        model_input=onnx_model_fp32,
        model_output=onnx_model_int8,
        weight_type=QuantType.QInt8
    )

sess = ort.InferenceSession(onnx_model_int8, providers=["CPUExecutionProvider"])
onnx_embeddings = []

start = time.perf_counter()
for batch in tqdm(batch_encode(sentences, tokenizer), desc="ONNX"):
    ort_inputs = {k: v.cpu().numpy() for k, v in batch.items()}
    outputs = sess.run(None, ort_inputs)
    emb = outputs[0].mean(axis=1)
    onnx_embeddings.append(emb)
onnx_time = time.perf_counter() - start
onnx_embeddings = np.vstack(onnx_embeddings)
print(f"ONNX Runtime INT8: total {onnx_time:.2f}s, avg {onnx_time/N_SENTENCES*1000:.2f} ms/sentence\n")

# ----------------- Quick embedding shapes & cosine -----------------
print("Embedding shapes:", pt_embeddings.shape, ov_embeddings.shape, onnx_embeddings.shape)
cos_sim_ov = np.sum(pt_embeddings * ov_embeddings, axis=1) / (np.linalg.norm(pt_embeddings, axis=1) * np.linalg.norm(ov_embeddings, axis=1))
cos_sim_onnx = np.sum(pt_embeddings * onnx_embeddings, axis=1) / (np.linalg.norm(pt_embeddings, axis=1) * np.linalg.norm(onnx_embeddings, axis=1))
print(f"Mean cosine similarity FP32 vs OpenVINO INT8: {cos_sim_ov.mean():.4f}")
print(f"Mean cosine similarity FP32 vs ONNX INT8: {cos_sim_onnx.mean():.4f}\n")

# ----------------- Semantic similarity check -----------------
sentence_pairs = [
    ("I love machine learning", "I enjoy studying AI"),
    ("The cat sits on the mat", "A dog is in the garden"),
    ("Transformers are powerful NLP models", "BERT is also an NLP model"),
    ("I went to the store", "I bought some groceries"),
    ("The weather is nice today", "It is sunny and warm outside"),
    ("Eu amo aprendizado de máquina", "Eu gosto de estudar IA"),
    ("O gato senta no tapete", "Um cachorro está no jardim"),
    ("Transformers são modelos NLP poderosos", "BERT também é um modelo NLP"),
    ("Eu fui à loja", "Eu comprei alguns mantimentos"),
    ("O tempo está agradável hoje", "Está ensolarado e quente lá fora")
]

print("Semantic similarity comparison (cosine) for sample pairs:\n")
for s1, s2 in sentence_pairs:
    emb_fp32_1 = get_embedding(pt_model, tokenizer, s1)
    emb_fp32_2 = get_embedding(pt_model, tokenizer, s2)
    emb_ov_1 = get_embedding(ov_model, tokenizer, s1)
    emb_ov_2 = get_embedding(ov_model, tokenizer, s2)
    emb_onnx_1 = get_embedding(sess, tokenizer, s1)
    emb_onnx_2 = get_embedding(sess, tokenizer, s2)

    sim_fp32 = cosine_sim(emb_fp32_1, emb_fp32_2)
    sim_ov = cosine_sim(emb_ov_1, emb_ov_2)
    sim_onnx = cosine_sim(emb_onnx_1, emb_onnx_2)

    print(f"Pair: '{s1}' <> '{s2}'")
    print(f"FP32 cosine: {sim_fp32:.4f} | OpenVINO INT8: {sim_ov:.4f} | ONNX INT8: {sim_onnx:.4f}\n")

# Optional: correlation over all pairs
sims_fp32, sims_ov, sims_onnx = [], [], []
for s1, s2 in sentence_pairs:
    emb_fp32_1 = get_embedding(pt_model, tokenizer, s1)
    emb_fp32_2 = get_embedding(pt_model, tokenizer, s2)
    emb_ov_1 = get_embedding(ov_model, tokenizer, s1)
    emb_ov_2 = get_embedding(ov_model, tokenizer, s2)
    emb_onnx_1 = get_embedding(sess, tokenizer, s1)
    emb_onnx_2 = get_embedding(sess, tokenizer, s2)

    sims_fp32.append(cosine_sim(emb_fp32_1, emb_fp32_2))
    sims_ov.append(cosine_sim(emb_ov_1, emb_ov_2))
    sims_onnx.append(cosine_sim(emb_onnx_1, emb_onnx_2))

print("Spearman correlation FP32 vs OpenVINO INT8:", spearmanr(sims_fp32, sims_ov).correlation)
print("Spearman correlation FP32 vs ONNX INT8:", spearmanr(sims_fp32, sims_onnx).correlation)

