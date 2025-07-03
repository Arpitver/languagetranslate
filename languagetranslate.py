
from transformers import MarianMTModel, MarianTokenizer

# Load pre-trained MarianMT model and tokenizer
model_name = 'Helsinki-NLP/opus-mt-en-hi'
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)
# Input sentence
text = input("Enter your message to translate into hindi")
# Tokenize using SentencePiece (via MarianTokenizer)
inputs = tokenizer(text, return_tensors="pt", padding=True)
# Generate translation
translated_tokens = model.generate(**inputs)
# Decode translation
translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
print(translated_text)