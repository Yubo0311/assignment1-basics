import numpy.typing as npt  
import torch
import numpy
import einx
def get_batch(dataset: npt.NDArray, batch_size: int, context_length: int, device: str|torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a batch of token ids with size [batch_size, context_length]

    Args:
        dataset (npt.NDArray): loaded numpy dataset
        batch_size (int): batch size
        context_length (int): context length, same as the target transformer LM
        device (str): device to put tensor on

    Returns:
        tuple[torch.Tensor, torch.Tensor]: _description_
    """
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
    return (torch.tensor(dataset[ids1], device=device, dtype=torch.int64), torch.tensor(dataset[ids2],device=device, dtype = torch.int64))
