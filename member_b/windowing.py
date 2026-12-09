"""Token-aware overlapping evidence windows."""
from collections import OrderedDict
import threading

try:
    from .config import MODEL_NAME, WINDOW_SIZE, WINDOW_OVERLAP
except ImportError:
    from config import MODEL_NAME, WINDOW_SIZE, WINDOW_OVERLAP

_WINDOW_CACHE: OrderedDict[tuple, list[dict]] = OrderedDict()
_WINDOW_CACHE_LOCK = threading.RLock()
_WINDOW_CACHE_MAX = 2048


def load_tokenizer(model_name=MODEL_NAME):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name)


def split_into_windows(text, tokenizer, window_size=WINDOW_SIZE, overlap=WINDOW_OVERLAP):
    text = (text or "").strip()
    if not text:
        return []
    if window_size <= 0 or overlap < 0 or overlap >= window_size:
        raise ValueError("Require window_size > overlap >= 0")

    tok_id = getattr(tokenizer, "name_or_path", None) or id(tokenizer)
    cache_key = (tok_id, int(window_size), int(overlap), text)
    with _WINDOW_CACHE_LOCK:
        cached = _WINDOW_CACHE.get(cache_key)
        if cached is not None:
            _WINDOW_CACHE.move_to_end(cache_key)
            return [dict(w) for w in cached]

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= window_size:
        windows = [{
            "text": text,
            "window_index": 0,
            "start_token": 0,
            "end_token": len(token_ids),
        }]
    else:
        step = window_size - overlap
        windows = []
        for start in range(0, len(token_ids), step):
            end = min(start + window_size, len(token_ids))
            ids = token_ids[start:end]
            window_text = tokenizer.decode(ids, skip_special_tokens=True).strip()
            if window_text:
                windows.append({
                    "text": window_text,
                    "window_index": len(windows),
                    "start_token": start,
                    "end_token": end,
                })
            if end >= len(token_ids):
                break

    with _WINDOW_CACHE_LOCK:
        _WINDOW_CACHE[cache_key] = windows
        _WINDOW_CACHE.move_to_end(cache_key)
        while len(_WINDOW_CACHE) > _WINDOW_CACHE_MAX:
            _WINDOW_CACHE.popitem(last=False)
    return [dict(w) for w in windows]
