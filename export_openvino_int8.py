from pathlib import Path
from transformers import AutoModel, AutoTokenizer
from optimum.intel.openvino import OVQuantizer, OVConfig
from datasets import load_dataset, concatenate_datasets
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ======== CONFIGURAÇÕES ========
model_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
output_dir = Path("openvino-paraphrase-int8")
output_dir.mkdir(exist_ok=True)

# ======== BAIXA MODELO PYTORCH ========
pt_model = AutoModel.from_pretrained(model_id)

# Dataset de calibração (para quantização estática)
tokenizer = AutoTokenizer.from_pretrained(model_id)
#calibration_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train[:1%]")

def preprocess_function(examples):
    """
    This function takes a batch of examples, combines the text from
    'sentence1' and 'sentence2', and then tokenizes them.
    """
    # The fix is here: access the correct columns and combine them
    sentences_to_tokenize = examples["text"]
    
    # Tokenize the combined list of sentences
    return tokenizer(
        sentences_to_tokenize,
        padding="max_length",
        max_length=128,
        truncation=True
    )

#calibration_dataset = calibration_dataset.map(
#    preprocess_function,
#    batched=True,
#)

# ======== CONFIGURAÇÃO DO QUANTIZER ========
ov_config = OVConfig(
    dtype="int8",
    quantization_approach="static",
)

quantizer = OVQuantizer.from_pretrained(pt_model, ov_config=ov_config)

# ======== EXPORTAÇÃO PARA OPENVINO INT8 ========
quantizer.quantize(
    #calibration_dataset=calibration_dataset,
    save_directory=output_dir,
    batch_size=1
)

print(f"Modelo OpenVINO INT8 exportado para: {output_dir.resolve()}")

