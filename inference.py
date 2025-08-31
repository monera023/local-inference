
import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print(f"Done importing libraries..")

class CustomLLMInference:
    def __init__(self, model_name: str = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", device: str = "auto"):
        """
        Model name for HuggingFace Hub or local path.
        Device to run the model on (e.g., 'cpu', 'cuda').
        """
        self.device = self._setup_device(device)
        print(f"Loading model '{model_name}' on device '{self.device}'")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            # torch_dtype is for model weights precision and if it is float32 then it will use more memory but it is suitable for CPU
            # because most CPUs do not support float16 operations and will run slower if float16 is used. GPUs have better support for float16 operations and will run faster if float16 is used.
            # So its mostly hardware dependent.
            device_map=self.device if self.device == "cuda" else None
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print(f"Model loaded successfully.. with {self.model.num_parameters()} parameters")
        
    
    def _setup_device(self, device: str):
        if device == "auto":
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
    
    
    def sample_token(self, logits: torch.Tensor, sampling_strategy: str = "greedy", temperature: float = 1.0, top_k: int = 50) -> int:
        """
        Sample a token based on the given logits and sampling strategy.
        """
        if sampling_strategy == "greedy":
            return torch.argmax(logits).item()
        elif sampling_strategy == "sampling":
            probs = torch.softmax(logits / temperature, dim=-1)
            return torch.multinomial(probs, num_samples=1).item()
        # What does torch.softmax do?
        # It converts logits to probabilities by applying the softmax function.
        # Why do we divide logits by temperature?
        # Dividing by temperature controls the randomness of the sampling.
        # A lower temperature makes the model more confident (less random), while a higher temperature makes it more random.
        # Precise tasks like translation may benefit from lower temperatures, while creative tasks like story generation may benefit from higher temperatures.
        elif sampling_strategy == "top_k":
            top_k_logits, top_k_indices = torch.topk(logits, top_k)
            top_k_probs = torch.softmax(top_k_logits / temperature, dim=-1)
            sampled_index = torch.multinomial(top_k_probs, num_samples=1).item()
            # Why convert to torch.multinomial? Give an example.
            # torch.multinomial samples from a probability distribution.
            # For example, if we have probabilities [0.1, 0.3, 0.6], torch.multinomial can sample an index based on these probabilities.
            # In this case, index 2 (with probability 0.6) is more likely to be sampled than index 0 (with probability 0.1).
            # Does it always return the index with highest probability?
            # No, it samples based on the probabilities, so it can return any index, but indices with higher probabilities are more likely to be returned.
            return top_k_indices[sampled_index].item()
        else:
            raise ValueError(f"Unknown sampling strategy: {sampling_strategy}")


    
    def generate_text(self, prompt: str, max_new_tokens: int = 50, sampling_strategy: str = "greedy", temperature: float = 1.0, top_k: int = 50, verbose: bool = True): 
        """
        Generate text based on the given prompt.
        
        Args:
            prompt (str): The input text prompt.
            max_new_tokens (int): Maximum number of new tokens to generate.
            sampling_strategy (str): Sampling strategy to use ('greedy', 'top_k', 'top_p', 'temperature').
            temperature (float): Temperature for sampling (only used if sampling_strategy is 'temperature').
            top_k (int): Top-K value for sampling (only used if sampling_strategy is 'top_k').
            verbose (bool): Whether to print the timing details.        
        Returns:
            str: The generated text.
        """
        start_time = time.time()
        # Tokenize the input prompt
        tokenize_start = time.time()
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        tokenize_time = time.time() - tokenize_start
        # What does the return_tensors="pt" do?
        # It returns the input as a PyTorch tensor. This is useful because the model expects input in tensor format.
        # What other options are there for return_tensors?
        # "tf" for TensorFlow tensors, "np" for NumPy arrays, and "jax" for JAX arrays.

        if verbose:
            print(f"Input prompt = {prompt}")
            print(f"Input tokens = {input_ids.shape[1]}")
            print(f"Tokenization time: {tokenize_time:.2f} seconds")
        
        generated_tokens = []
        past_key_values = None
        token_times = []

        # === PREFILL PHASE ===
        prefill_start = time.time()

        with torch.no_grad():
            # This with statement is used to disable gradient calculation, which reduces memory consumption and speeds up computation.
            # As we are only doing inference and not training, we don't need gradients.

            # Process entire prompt in one go to get past_key_values
            outputs = self.model(input_ids=input_ids, past_key_values=None, use_cache=True)
            logits = outputs.logits[0, -1, :]  # Get logits for the last token
            # Explain what we get by doing outputs.logits[0, -1, :]
            # outputs.logits has shape (batch_size, sequence_length, vocab_size)
            # By doing outputs.logits[0, -1, :], we are selecting the logits for the last token in the sequence
            # and for the first (and only) item in the batch.
            # This gives us a tensor of shape (vocab_size,) which contains the logits for all tokens in the vocabulary
            # Why is batch_size 1 here?
            # Because we are only processing one prompt at a time.
            past_key_values = outputs.past_key_values  # Cache KV pairs

        
        # Sample first token
        next_token = self.sample_token(logits, sampling_strategy, temperature, top_k)
        generated_tokens.append(next_token)

        prefill_time = time.time() - prefill_start
        first_token_time = time.time() - start_time

        if verbose:
            print(f"Prefill time: {prefill_time:.2f} seconds")
            print(f"Time to first token: {first_token_time:.2f} seconds")
            print(f"First token: {self.tokenizer.decode([next_token])}")
        
        print(f"[DEBUG] Max_tokens = {max_new_tokens}")
        # Generation Loop
        for i in range(max_new_tokens - 1):
            print(f"[DEBUG] Generating token {i+2}/{max_new_tokens}")
            token_start = time.time()

            with torch.no_grad():
                next_token_tensor = torch.tensor([[next_token]], device=self.device)
                # Why do we need to create a tensor for next_token?
                # The model expects input in tensor format, so we need to convert the next_token (which is an integer) to a tensor.
                
                try:
                    output = self.model(input_ids=next_token_tensor, past_key_values=past_key_values, use_cache=True)
                    print(f"[DEBUG] Model inference completed")
                except Exception as e:
                    print(f"Error during model inference: {e}")
                    break
                print(f"[DEBUG] Output obtained from model")
                # Previously we passed the entire input_ids, but now we only pass the last generated token. Why?
                # Because we are using past_key_values to cache the previous computations.
                # This allows us to generate text token by token without reprocessing the entire sequence.
                logits = outputs.logits[0, -1, :]
                # Here outputs.logits has shape (1, 1, vocab_size) because we are only processing one token at a time. So -1 means the last (and only) token.
                past_key_values = output.past_key_values  # Update KV cache
            
            
            next_token = self.sample_token(logits, sampling_strategy, temperature, top_k)
            generated_tokens.append(next_token)

            token_time = time.time() - token_start
            token_times.append(token_time)

            if next_token == self.tokenizer.eos_token_id:
                # Stop if EOS token is generated
                if verbose:
                    print("EOS token generated, stopping.")
                break

        total_time = time.time() - start_time
        # Calculate stats
        avg_token_time = sum(token_times) / len(token_times) if token_times else 0
        tokens_per_sec = len(generated_tokens)/ (total_time - prefill_time - tokenize_time) if total_time > prefill_time else 0

        # Get actual generated text
        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        full_response = prompt + generated_text

        results = {
            "generated_text": full_response,
            "full_response": full_response,
            "timing": {
                "tokenization_time": tokenize_time,
                "prefill_time": prefill_time,
                "total_time": total_time,
                "time_to_first_token": first_token_time,
                "avg_token_time": avg_token_time,
                "tokens_per_second": tokens_per_sec
            },
            "token_times": token_times
        }
        if verbose:
            print(f"Generated text: {generated_text}")
            print(f"Total tokens generated = {len(generated_tokens)}")
            print(f"Total time: {total_time:.2f} seconds")
            print(f"Average time per token: {avg_token_time:.2f} seconds")
            print(f"Tokens per second (excluding prefill and tokenization): {tokens_per_sec:.2f}")
        
        return results


def main():
    parser = argparse.ArgumentParser(description="Custom LLM Inference")
    parser.add_argument("--prompt", type=str, required=True, help="Input text prompt")
    parser.add_argument("--max_tokens", type=int, default=50, help="Maximum number of new tokens to generate")
    parser.add_argument("--sampling_strategy", type=str, default="greedy", choices=["greedy", "sampling", "top_k"], help="Sampling strategy to use")

    args = parser.parse_args()

    llm = CustomLLMInference()
    result = llm.generate_text(prompt=args.prompt, max_new_tokens=args.max_tokens, sampling_strategy=args.sampling_strategy, verbose=True)
    print(result)

if __name__ == "__main__":
    main()



            




        
