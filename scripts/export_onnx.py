"""PyTorch checkpoint -> ONNX (fp32 and dynamic int8)."""
import sys, os, shutil, torch
from transformers import AutoModelForSequenceClassification
from onnxruntime.quantization import quantize_dynamic, QuantType
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
m = AutoModelForSequenceClassification.from_pretrained(src, attn_implementation="eager").eval()


class W(torch.nn.Module):
    def __init__(s): super().__init__(); s.m = m
    def forward(s, input_ids, attention_mask): return s.m(input_ids=input_ids, attention_mask=attention_mask).logits


x = torch.randint(5, 999, (2, 40)); f = out + "/fp32.onnx"
b, s = torch.export.Dim("b", min=1, max=512), torch.export.Dim("s", min=2, max=512)
torch.onnx.export(W(), (x, torch.ones_like(x)), f, input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  dynamic_shapes={"input_ids": {0: b, 1: s}, "attention_mask": {0: b, 1: s}}, dynamo=True, external_data=False)
quantize_dynamic(f, out + "/model.onnx", weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gather"])
shutil.copy(src + "/tokenizer.json", out)
os.remove(f)
print({n: round(os.path.getsize(out + "/" + n) / 1e6) for n in os.listdir(out)})
