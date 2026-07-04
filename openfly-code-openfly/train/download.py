# Load model directly
# from transformers import OpenVLAForActionPrediction
# model = OpenVLAForActionPrediction.from_pretrained("IPEC-COMMUNITY/openfly-agent-7b", torch_dtype="auto")


# Use a pipeline as a high-level helper
from transformers import pipeline

pipe = pipeline("image-text-to-text", model="IPEC-COMMUNITY/openfly-agent-7b")