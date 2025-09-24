from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

model_name = "aaditya/Llama3-OpenBioLLM-8B"
AutoTokenizer.from_pretrained(model_name)
AutoModel.from_pretrained(model_name)

# Not sure if this is needed
model_name = "en_core_sci_lg"
import spacy

spacy.load(model_name)
