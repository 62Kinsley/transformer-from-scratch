import argparse
import json
import os
import math

import tiktoken
import torch
from omegaconf import OmegaConf
from tqdm import trange
from lm.model import DecoderLM
from lm.utils import determine_device, enable_tf32


def softmax_with_temperature(
    logits: torch.FloatTensor, temperature: float
) -> torch.FloatTensor:
    """Turns logits into probabilities under softmax (with temperature)

    Args:
        logits: a 2d torch tensor of token ids (B x V)
        temperature: temperature of the softmax function

    Returns:
        a 2d torch tensor of token probabilities (B x V)
    """

    # to avoid division by 0
    temperature = max(temperature, 1e-5)
    return torch.softmax(logits / temperature, dim=-1)


@torch.inference_mode()
def generate(
    model: DecoderLM,
    device: str,
    tokenizer: tiktoken.Encoding,
    prefixes: list[str],
    batch_size: int,
    max_new_tokens: int = 32,
    temperature: float = 0.1,
) -> list[str]:
    """Generates completions conditioned on prefixes; computes perplexity

    Args:
        model: the language model
        device: device to put the tensors on
        tokenizer: the tokenizer
        prefixes: a list of strings as prefixes for generation
        batch_size: number of prefixes to batch together during generation
        max_new_tokens: the number of tokens to generate for each prefix
        temperature: temperature parameter of softmax

    Returns:
        a list of strings (continuations to prefixes)

    Note: you should implement a batched version of this function by
        left-padding tokenized prefixes with `tokenizer.eot_token` so that all
        sequences have equal length. `attention_mask` should be set to 0.0 for
        padding tokens, and 1.0 everywhere else.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")

    generations = []
    total_nll = 0.0
    total_tokens = 0
    model.eval()

    for start in trange(0, len(prefixes), batch_size):
        batch = prefixes[start:start + batch_size]
        encoded = [
            tokenizer.encode(text) or [tokenizer.eot_token]
            for text in batch
        ]

        # Keep each input within the learned positional embedding limit.
        encoded = [tokens[-model.n_positions:] for tokens in encoded]
        width = max(map(len, encoded))

        input_ids = torch.full(
            (len(batch), width),
            tokenizer.eot_token,
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros(
            (len(batch), width), dtype=torch.float32, device=device
        )

        for row, tokens in enumerate(encoded):
            input_ids[row, -len(tokens):] = torch.tensor(
                tokens, dtype=torch.long, device=device
            )
            attention_mask[row, -len(tokens):] = 1.0

        generated_tokens = []

        for _ in range(max_new_tokens):
            context = input_ids[:, -model.n_positions:]
            mask = attention_mask[:, -model.n_positions:]

            logits = model(context, attention_mask=mask)[:, -1, :]
            probs = softmax_with_temperature(logits, temperature)
            next_token = torch.multinomial(probs, num_samples=1)

            # Score only the new tokens using the untempered model distribution.
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            total_nll -= log_probs.gather(1, next_token).sum().item()
            total_tokens += len(batch)

            generated_tokens.append(next_token)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones(
                        (len(batch), 1),
                        dtype=attention_mask.dtype,
                        device=device,
                    ),
                ],
                dim=1,
            )

        if generated_tokens:
            continuation = torch.cat(generated_tokens, dim=1).tolist()
            generations.extend(tokenizer.decode(tokens) for tokens in continuation)
        else:
            generations.extend([""] * len(batch))

    perplexity = (
        math.exp(total_nll / total_tokens)
        if total_tokens else float("nan")
    )
    print(f"Perplexity: {perplexity}")
    return generations


def main():
    enable_tf32()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=OmegaConf.load,
        required=True,
        help="the yaml config file used for model training",
    )
    parser.add_argument(
        "--prefixes",
        type=str,
        required=True,
        help="a json file with a list of strings as prefixes for generation",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=32,
        help="number of new tokens to generate",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.1, help="temperature in sampling"
    )

    args = parser.parse_args()
    config = args.config
    with open(args.prefixes) as f:
        prefixes = [json.loads(line)["prefix"] for line in f]
    max_new_tokens = args.max_new_tokens
    temperature = args.temperature

    # initialize tokenizer and model
    model_path = os.path.join(config.output_dir, "model.pt")
    assert os.path.exists(model_path), f"no model checkpoint at {model_path}"
    tokenizer = tiktoken.get_encoding(config.tokenizer_encoding)
    device = determine_device() if config.device == "auto" else config.device
    model = DecoderLM(tokenizer.n_vocab, **config.model_config).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    # generate and save outputs
    model.eval()
    generations = generate(
        model,
        device,
        tokenizer,
        prefixes,
        config.batch_size,
        max_new_tokens,
        temperature,
    )

    generation_path = os.path.join(config.output_dir, "generation.jsonl")
    print(f"writing generations to {generation_path}")
    with open(generation_path, "w") as f:
        for prefix, generation in zip(prefixes, generations):
            json.dump({"prefix": prefix, "generation": generation}, f)
            f.write("\n")

    print("done!")


if __name__ == "__main__":
    main()
