import torch
from transformers import pipeline
import config

_generator = None

def get_generator():
    global _generator
    if _generator is None:
        if torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            _generator = pipeline(
                "text-generation",
                model=config.LLM_MODEL,
                max_new_tokens=300,
                device_map="auto",
                model_kwargs={"quantization_config": bnb_config}
            )
        else:
            _generator = pipeline(
                "text-generation",
                model=config.LLM_MODEL,
                max_new_tokens=300,
                device=-1
            )
    return _generator

SYSTEM_PROMPT = """
You are a technical documentation assistant.
Answer ONLY using the provided documentation.
If the answer is not found, say: "The documentation does not specify this."
"""

def generate_answer(context, question):
    generator = get_generator()
    prompt = f"<s>[INST] {SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion:\n{question} [/INST]"
    
    response = generator(prompt)
    generated_text = response[0]["generated_text"]
    
    # Strip the prompt from the output
    if "[INST]" in generated_text:
        answer = generated_text.split("[/INST]")[-1].strip()
    else:
        answer = generated_text.replace(prompt, "").strip()
        
    return answer
