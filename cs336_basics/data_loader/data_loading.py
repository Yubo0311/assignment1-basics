import numpy.typing as npt  
import torch
import numpy
import einx
def get_batch(dataset: npt.NDArray, batch_size: int, context_length: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(dataset)
    legit_end = n-context_length
    legit_begin = 0
    assert legit_end>legit_begin
    ids = numpy.random.randint(legit_begin, legit_end, [batch_size, ])
    ids = einx.id("batch_size -> batch_size 1", ids)
    offset1 = einx.id("context_len -> 1 context_len", numpy.arange(0, context_length))
    offset2 = numpy.arange(1, context_length+1, 1).reshape([1, context_length])
    ids1 = ids+offset1
    ids2 = ids+offset2
    return (torch.tensor(dataset[ids1], device=device), torch.tensor(dataset[ids2],device=device))
