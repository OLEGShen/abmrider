import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

MODEL_PATH = "/home/syf/.cache/modelscope/hub/models/Qwen/Qwen3-8B"

class MockTokenizer:
    def __init__(self):
        self.eos_token_id = 0
    
    def __call__(self, text, return_tensors="pt"):
        # Dummy inputs
        class Inputs:
            input_ids = torch.tensor([[1]])
            def to(self, device): return self
        return Inputs()
    
    def decode(self, *args, **kwargs):
        return """
        {
          "reasoning": "Mock reasoning: Balanced distribution to avoid competition.",
          "zone_probs": {"Z1": 0.1, "Z2": 0.1, "Z3": 0.1, "Z4": 0.1, "Z5": 0.1, "Z6": 0.1, "Z7": 0.1, "Z8": 0.1, "Z9": 0.1, "Z10": 0.1},
          "strategy_probs": {"aggressive": 0.3, "normal": 0.4, "relaxed": 0.3}
        }
        """

class MockModel:
    def __init__(self):
        self.device = "cpu"
    
    def generate(self, **kwargs):
        return [None] # Dummy output

def load_model(mock=False):
    if mock:
        print("Loading MOCK model for fast simulation...")
        return MockTokenizer(), MockModel()

    print(f"Loading model from {MODEL_PATH}...")
    try:
        # Check for multiple GPUs
        device_count = torch.cuda.device_count()
        print(f"Available GPUs: {device_count}")
        max_memory = {}
        if device_count > 0:
            for i in range(device_count):
                free_mem, total_mem = torch.cuda.mem_get_info(i)
                # Reserve 2GB buffer
                usable_mem = max(0, free_mem - 2 * 1024**3) 
                max_memory[i] = f"{int(usable_mem / 1024**3)}GiB"
                print(f"GPU {i}: Free {free_mem/1024**3:.2f}GiB / Total {total_mem/1024**3:.2f}GiB -> Allocating {max_memory[i]}")
        
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, 
            device_map="auto",
            max_memory=max_memory,
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        print(f"Model loaded successfully. Device map: {model.hf_device_map}")
        return tokenizer, model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def get_llm_response(model, tokenizer, prompt, max_new_tokens=1024):
    # Check if mock
    if isinstance(model, MockModel):
        return tokenizer.decode()
        
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens, 
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()
