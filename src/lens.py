import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import jlens

jlens.configure_logging()

# module level — just strings
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_FILE = "qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt"
MODEL_NAME = "Qwen/Qwen3-4B"

def load(model_name=MODEL_NAME, device="mps", dtype=torch.bfloat16):
    """from_pretrained + from_hf + JacobianLens.from_pretrained.
    -> (lm, lens). Pin the neuronpedia repo/filename here, one place."""
    hf_model = AutoModelForCausalLM.from_pretrained(
    model_name, dtype=dtype).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    lm = jlens.from_hf(hf_model, tokenizer)

    lens = jlens.JacobianLens.from_pretrained(
        LENS_REPO, filename = LENS_FILE
    )

    #SAFETY CHECK
    # check(lm, lens, "Hello!")

    return lm, lens
    

def grid(lm, lens, prompt, layers=None, k=10, use_jacobian=True):
    """One apply() call -> decoded top-k per (layer, position).
    -> {layer: [[str] * k per position]}, plus the token strings for the
    sequence so you can label columns."""
    if layers is None:
        sl = lens.source_layers
        layers = sl[::4] + [sl[-1]]      # grid default
    
    # We pass the wrapped lm, the string prompt, and the layers
    jlens_logits, model_logits, input_ids = lens.apply(
        lm, 
        prompt, 
        layers=layers, 
        use_jacobian=use_jacobian
    )
    
    # Get the sequence of token strings for labeling columns
    # input_ids = lm.tokenizer.encode(prompt)
    tokens = [lm.tokenizer.decode([t]) for t in input_ids]
    
    res = {}
    for layer in layers:
        layer_res = []
        # jlens_logits[layer] has shape [seq_len, vocab_size]
        for pos_logits in jlens_logits[layer]:
            topk_indices = pos_logits.topk(k).indices
            decoded = [lm.tokenizer.decode([t]) for t in topk_indices]
            layer_res.append(decoded)
        res[layer] = layer_res
        
    return res, tokens
    

def check(lm, lens, prompt):
    """Sanity: top-5 from lens_logits at the LAST layer vs model_logits,
    printed side by side. If these disagree, stop."""
    last_layer = [lens.source_layers[-1]]
    
    ll, ml, _ = lens.apply(lm, prompt, layers=[lm.n_layers - 1],
                       positions=[-1], use_jacobian=False)
    assert torch.equal(ll[lm.n_layers - 1], ml)
    
    # Run the lens on just the last layer, at the last position
    jlens_logits, model_logits, _ = lens.apply(
        lm, 
        prompt, 
        layers=last_layer,
        positions=[-1]
    )
    
    def top5(logits):
        return [lm.tokenizer.decode([t]) for t in logits.topk(5).indices]
        
    lens_top5 = top5(jlens_logits[last_layer[0]][0])
    model_top5 = top5(model_logits[0])
    
    print(f"Lens (Layer {last_layer[0]}): {lens_top5}")
    print(f"Model: {model_top5}")
    
    # if lens_top5 != model_top5:
    #     raise ValueError("Mismatch between Jacobian Lens at last layer and actual model output! They should match perfectly.")
