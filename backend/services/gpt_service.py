import sys
from pathlib import Path
import threading

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_TRAINING_DIR = PROJECT_ROOT / "model_training"
sys.path.insert(0, str(MODEL_TRAINING_DIR))

TOKENIZER_FILE = (
    MODEL_TRAINING_DIR
    / "tokenizer"
    / "tinystories_bpe_v1"
    / "tokenizer.json"
)

CHECKPOINT_FILE = (
    MODEL_TRAINING_DIR
    / "checkpoints"
    / "gpt_checkpoint.pth"
)

MAX_NEW_TOKENS = 150
TEMPERATURE = 0.8
TOP_K = 50
TOP_P = 0.9

_model = None
_tokenizer = None
_torch = None
_device = None
_bos_id = None
_eos_id = None
_block_size = None
_load_lock = threading.Lock()


def _load_model():
    global _model, _tokenizer, _torch, _device
    global _bos_id, _eos_id, _block_size

    if _model is not None:
        return

    with _load_lock:
        if _model is not None:
            return

        if not TOKENIZER_FILE.is_file():
            raise RuntimeError(
                f"GPT tokenizer not found: {TOKENIZER_FILE}"
            )
        if not CHECKPOINT_FILE.is_file():
            raise RuntimeError(
                f"GPT model checkpoint not found: {CHECKPOINT_FILE}"
            )

        try:
            import torch
            from tokenizers import Tokenizer
            from model.gpt import GPT, BLOCK_SIZE
        except ImportError as exc:
            raise RuntimeError(
                "GPT dependencies are missing. Install torch and tokenizers."
            ) from exc

        tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
        bos_id = tokenizer.token_to_id("[BOS]")
        eos_id = tokenizer.token_to_id("[EOS]")
        if bos_id is None or eos_id is None:
            raise RuntimeError("BOS or EOS token not found.")

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        model = GPT(
            num_layers=4,
            num_heads=4,
            dropout=0.0
        ).to(device)
        checkpoint = torch.load(
            CHECKPOINT_FILE,
            map_location=device,
            weights_only=True
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        _torch = torch
        _tokenizer = tokenizer
        _model = model
        _device = device
        _bos_id = bos_id
        _eos_id = eos_id
        _block_size = BLOCK_SIZE

        print("AI Tutor GPT model loaded successfully.")
        print("Device:", device)

def generate_response(prompt: str):
    if not CHECKPOINT_FILE.is_file():
        from services.gemini_service import generate_text_response

        return generate_text_response(prompt)

    _load_model()

    encoded = _tokenizer.encode(prompt)
    input_ids = [_bos_id] + encoded.ids
    input_tensor = _torch.tensor(
        [input_ids],
        dtype=_torch.long,
        device=_device
    )

    generated_ids = input_ids.copy()
    with _torch.no_grad():
        for _ in range(MAX_NEW_TOKENS):
            model_input = input_tensor[:, -_block_size:]
            logits = _model(model_input)
            next_token_logits = logits[:, -1, :]
            next_token_logits = next_token_logits / TEMPERATURE
            # Top-K filtering
            k = min(TOP_K, next_token_logits.size(-1))
            top_values, _ = _torch.topk(
                next_token_logits,
                k=k
            )
            threshold = top_values[:, -1].unsqueeze(-1)
            next_token_logits = next_token_logits.masked_fill(
                next_token_logits < threshold,
                float("-inf")
            )
            # Top-P filtering
            sorted_logits, sorted_indices = _torch.sort(
                next_token_logits,
                descending=True
            )
            sorted_probs = _torch.softmax(
                sorted_logits,
                dim=-1
            )
            cumulative_probs = _torch.cumsum(
                sorted_probs,
                dim=-1
            )
            sorted_indices_to_remove = cumulative_probs > TOP_P
            sorted_indices_to_remove[..., 1:] = (
                sorted_indices_to_remove[..., :-1].clone()
            )
            sorted_indices_to_remove[..., 0] = False
            indices_to_remove = _torch.zeros_like(
                next_token_logits,
                dtype=_torch.bool
            )
            indices_to_remove.scatter_(
                1,
                sorted_indices,
                sorted_indices_to_remove
            )
            next_token_logits = next_token_logits.masked_fill(
                indices_to_remove,
                float("-inf")
            )
            # Convert logits into probabilities
            probabilities = _torch.softmax(
                next_token_logits,
                dim=-1
            )
            # Select next token
            next_token = _torch.multinomial(
                probabilities,
                num_samples=1
            )
            next_token_id = next_token.item()
            if next_token_id == _eos_id:
                break
            generated_ids.append(next_token_id)
            input_tensor = _torch.cat(
                [input_tensor, next_token],
                dim=1
            )
    response = _tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )
    return response.strip()