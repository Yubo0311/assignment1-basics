import torch
import cs336_basics
import einx
from cs336_basics.type_aliases import DeviceString
from typing import Optional
from cs336_basics.transformer import Transformer_LM
from .func import softmax
from cs336_basics.tokenizer import Tokenizer
@torch.no_grad()
def decode(
        prompt:str,
        max_tokens:int,
        temperature:float,
        tokenizer:Tokenizer,
        transformer_LM:Transformer_LM,
        threshold_p:float=1,
        ):

    assert len(prompt)>0
    assert 0<threshold_p<=1
    assert temperature>=0
    context_length = transformer_LM.context_length
    encoded_prompt = tokenizer.encode(prompt)
    prompt_length = len(encoded_prompt)
    reserved_length = max_tokens+prompt_length
    # reserve space for decoding
    device = next(transformer_LM.parameters()).device
    batch = torch.empty([1, reserved_length], device=device, dtype = torch.long)
    # fill in prompt tokens
    encoded_prompt_tensor = torch.tensor(encoded_prompt, dtype=torch.long, device=device)
    batch[0, :prompt_length] = encoded_prompt_tensor
    next_pos = prompt_length
    stop_id = tokenizer.vocab_to_id.get("<|endoftext|>".encode("utf-8"), -1)
    while next_pos<reserved_length:
        encoded = transformer_LM.forward(batch[:, max(0, next_pos-context_length):next_pos])
        candidates = encoded[0 , -1, :]
        if temperature==0:
            next_id = candidates.argmax(-1, True)
        else:
            next_prob = softmax(candidates, -1, temperature)
            if threshold_p<1:
                sorted_prob, indices = torch.sort(next_prob, dim=-1, descending=True)
                cumsum = torch.cumsum(sorted_prob, -1)-sorted_prob
                next_prob[indices[cumsum>=threshold_p]] = 0
                next_prob.divide_(next_prob.sum(-1))
            next_id = torch.multinomial(next_prob, 1)
        batch[..., next_pos:next_pos+1] = next_id
        if next_id[0] == stop_id:
            break
        next_pos+=1
    decoded = tokenizer.decode(batch[0, prompt_length:next_pos].tolist())
    return decoded



    
            
        



