"""Writes a tiny randomly initialised Qwen2 model and tokenizer for running the notebook on a CPU.

The model has the module names the notebook adapts (q_proj, k_proj, v_proj, o_proj) and the chat tokens it
looks for (<|im_start|>, <|im_end|>), so every code path runs; its outputs are meaningless but deterministic.
"""
import random
import sys

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

out = sys.argv[1]
special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

rng = random.Random(0)
names = ["Anna", "Tom", "Lea", "Marco", "Sara", "Paul"]
things = ["the report", "the tickets", "dinner", "the meeting", "the car", "the books"]
corpus = ["You are a helpful assistant.", "system", "user", "assistant",
          "Correct the grammar and spelling of this sentence. If it is already correct, repeat it unchanged. "
          "Reply with the corrected sentence only.",
          "Summarize this conversation in one or two sentences. Reply with the summary only.",
          "Read the text and answer the question with a short phrase from the text. Reply with the answer only.",
          "English German Spanish Italian Text: Question:"]
for _ in range(400):
    a, b, th = rng.choice(names), rng.choice(names), rng.choice(things)
    corpus += [f"{a} will bring {th} tomorrow morning.", f"{a}: Can you bring {th}?\n{b}: Yes, tomorrow.",
               f"{a} lives in Rome. {b} lives in Paris. Where does {a} live?"]

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=1200, special_tokens=special,
                                                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
fast.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
fast.save_pretrained(out)

torch.manual_seed(0)
config = Qwen2Config(vocab_size=len(fast), hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                     tie_word_embeddings=True, bos_token_id=None, eos_token_id=fast.eos_token_id,
                     pad_token_id=fast.pad_token_id)
Qwen2ForCausalLM(config).save_pretrained(out)
print("tiny model written to", out, "| vocab", len(fast))
