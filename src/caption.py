#!/usr/bin/env python3
"""
CLI: python src/caption.py path/to/image.jpg
Outputs a concise retail caption (<= 12 words).
If models/model.pt exists, tries to load; else uses detector fallback.
"""
import argparse, os, time
from PIL import Image
import torch
from pathlib import Path

# import our local modules
from utils import load_image, enforce_max_words
from model import EncoderCNN, DecoderLSTM  # model skeleton (used if you train)
from utils import HeuristicCaptioner  # detector-based fallback implemented in utils

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.pt"

def run_learned_captioner(img_pil, device='cpu', checkpoint_path=None, beam=1):
    """
    Attempts to load encoder+decoder from checkpoint_path and run inference.
    If checkpoint not available or loading fails, raise Exception.
    """
    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        raise FileNotFoundError("checkpoint not found")

    ckpt = torch.load(checkpoint_path, map_location=device)
    vocab = ckpt.get('vocab', None)
    idx2word = {int(k):v for k,v in ckpt.get('idx2word', {}).items()} if ckpt.get('idx2word') else None

    enc = EncoderCNN(encoded_dim=ckpt.get('encoded_dim',512), freeze=True).to(device)
    dec = DecoderLSTM(vocab_size=ckpt.get('vocab_size',10000)).to(device)

    enc.load_state_dict(ckpt['encoder_state'])
    dec.load_state_dict(ckpt['decoder_state'])
    enc.eval(); dec.eval()

    # preprocess image
    x = load_image(img_pil, size=(224,224)).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = enc(x)  # (1, dim)
        # greedy sampling (decoder.sample supports greedy)
        preds = dec.sample(feats, start_token=ckpt.get('start_token',1),
                           end_token=ckpt.get('end_token',2),
                           beam_size=beam, greedy=(beam==1), idx2word=idx2word)
    caption = preds[0] if isinstance(preds, list) else str(preds)
    return caption

def run_fallback(img_pil, device='cpu'):
    cap = HeuristicCaptioner(device=device)
    caption, meta = cap.generate_caption(img_pil)
    return caption, meta

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--checkpoint', default=str(MODEL_PATH))
    parser.add_argument('--beam', type=int, default=1)
    args = parser.parse_args()

    img_path = args.image
    if not os.path.exists(img_path):
        print("Image not found:", img_path); return
    pil = Image.open(img_path).convert('RGB')

    # try learned model
    caption = None
    try:
        if os.path.exists(args.checkpoint):
            caption = run_learned_captioner(pil, device=args.device, checkpoint_path=args.checkpoint, beam=args.beam)
            caption = enforce_max_words(caption, 12)
            print(f'"{caption}"')
            return
    except Exception as e:
        print("Warning: learned captioner failed to run:", e)
        print("Falling back to detector-based heuristic.")

    caption, meta = run_fallback(pil, device=args.device)
    caption = enforce_max_words(caption, 12)
    print(f'"{caption}"')
    # optionally print meta
    # print(meta)

if __name__ == "__main__":
    main()
