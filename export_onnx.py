from pathlib import Path
from transformers import AutoModel, AutoTokenizer
from optimum.exporters.onnx import onnx_export_from_model

# Defina o ID do modelo
model_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
output_dir = Path("onnx-paraphrase")
output_dir.mkdir(exist_ok=True)

# Carregue o modelo PyTorch
pt_model = AutoModel.from_pretrained(model_id)

# Exporte para o formato ONNX
onnx_export_from_model(
    model=pt_model,
    config=None,  # Use None para configurações padrão
    output=output_dir,
    opset=21,  # Defina a versão do opset do ONNX
    device="cpu"  # Defina o dispositivo para exportação
)

print(f"Modelo ONNX exportado para {output_dir.resolve()}")

from onnxruntime.quantization import quantize_dynamic, QuantType

onnx_model_fp32 = "onnx-paraphrase/model.onnx"
onnx_model_int8 = "onnx-paraphrase/model-int8.onnx"

quantize_dynamic(
    model_input=onnx_model_fp32,
    model_output=onnx_model_int8,
    weight_type=QuantType.QInt8
)

print("ONNX INT8 model generated!")

