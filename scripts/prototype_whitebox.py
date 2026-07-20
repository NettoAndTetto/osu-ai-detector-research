from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "Mapperatorinator"


def _event_family(tokenizer, token: int) -> str:
    try:
        return tokenizer.decode(int(token)).type.value
    except Exception:
        return "special"


def _family_bounds(tokenizer, token: int) -> tuple[int, int]:
    try:
        event = tokenizer.decode(int(token))
        start = int(tokenizer.event_start[event.type])
        end = int(tokenizer.event_end[event.type])
        return start, end
    except Exception:
        return 0, int(tokenizer.vocab_size_out)


def _summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    def q(p: float) -> float:
        pos = (len(ordered) - 1) * p
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return ordered[lo]
        return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p10": q(0.1),
        "p25": q(0.25),
        "p50": q(0.5),
        "p75": q(0.75),
        "p90": q(0.9),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=("v29", "v30", "v31", "v32", "v32-mini"), required=True)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--start-ms", type=int)
    parser.add_argument("--end-ms", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--precision", choices=("fp32", "bf16", "amp"), default="bf16")
    args_cli = parser.parse_args()
    if args_cli.output is not None and not args_cli.output.is_absolute():
        args_cli.output = ROOT / args_cli.output

    sys.path.insert(0, str(VENDOR))
    os.chdir(VENDOR)

    # Importing the structured configs registers Hydra's /inference/base and
    # /diffusion/base nodes.  Without this, direct compose() is incomplete.
    import config  # noqa: F401, PLC0415
    import osu_diffusion.config  # noqa: F401, PLC0415
    import torch  # noqa: PLC0415
    from hydra import compose, initialize_config_dir  # noqa: PLC0415
    from omegaconf import OmegaConf  # noqa: PLC0415
    from slider import Beatmap  # noqa: PLC0415
    from inference import compile_args, load_model_with_server, setup_inference_environment  # noqa: PLC0415
    from osuT5.osuT5.inference.preprocessor import Preprocessor  # noqa: PLC0415
    from osuT5.osuT5.inference.processor import Processor, generation_config_from_beatmap  # noqa: PLC0415

    with initialize_config_dir(version_base="1.1", config_dir=str(VENDOR / "configs" / "inference")):
        cfg = compose(config_name=args_cli.config)
    inference_args = OmegaConf.to_object(cfg)
    inference_args.beatmap_path = str(args_cli.map.resolve())
    inference_args.audio_path = str(args_cli.audio.resolve())
    inference_args.output_path = str((ROOT / "artifacts" / "whitebox_tmp").resolve())
    inference_args.device = "cuda"
    inference_args.precision = args_cli.precision
    inference_args.attn_implementation = "sdpa"
    inference_args.compile = False
    inference_args.generate_positions = False
    inference_args.gamemode = 0
    compile_args(inference_args, verbose=False)
    setup_inference_environment(1337)

    model, tokenizer = load_model_with_server(
        inference_args.model_path,
        inference_args.train,
        inference_args.device,
        use_server=False,
        precision=inference_args.precision,
        attn_implementation=inference_args.attn_implementation,
        gamemode=0,
        auto_select_gamemode_model=inference_args.auto_select_gamemode_model,
    )
    preprocessor = Preprocessor(inference_args, parallel=False)
    processor = Processor(inference_args, model, tokenizer)
    audio = preprocessor.load(str(args_cli.audio.resolve()))
    sequences, frame_times, song_length = preprocessor.segment(audio)
    if args_cli.start_ms is not None:
        keep = frame_times >= args_cli.start_ms
        sequences, frame_times = sequences[keep], frame_times[keep]
    if args_cli.end_ms is not None:
        keep = frame_times < args_cli.end_ms
        sequences, frame_times = sequences[keep], frame_times[keep]
    if args_cli.max_windows is not None:
        sequences = sequences[: args_cli.max_windows]
        frame_times = frame_times[: args_cli.max_windows]

    beatmap = Beatmap.from_path(args_cli.map.resolve())
    generation_config = generation_config_from_beatmap(beatmap, args_cli.map.resolve(), tokenizer)
    gen_in, gen_out, required = processor._get_viable_template(
        in_context=inference_args.in_context,
        out_context=inference_args.output_type,
        extra_in_context=None,
        gamemode=0,
    )
    in_context = processor.get_in_context(
        in_context=gen_in,
        beatmap_path=str(args_cli.map.resolve()),
        extra_in_context=None,
        song_length=song_length,
    )
    # Mark every output context as provided, so Processor tokenizes the real
    # chart instead of presenting an empty generation target.
    out_context = processor.get_out_context(
        out_context=gen_out,
        generation_config=generation_config,
        given_context=gen_out,
        beatmap_path=str(args_cli.map.resolve()),
        extra_in_context=None,
        song_length=song_length,
        verbose=False,
    )
    model_kwargs = processor._get_model_cond_kwargs(generation_config)
    prompts, _, kwargses = processor._prepare_parallel_inputs(
        frame_times,
        song_length,
        in_context,
        out_context,
        model_kwargs,
        required,
    )

    by_family: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    windows = []
    for raw_frames, frame_time, prompt, window_kwargs in zip(sequences, frame_times, prompts, kwargses):
        sos_positions = (prompt[0] == tokenizer.sos_id).nonzero(as_tuple=True)[0]
        if len(sos_positions) == 0 or prompt.shape[1] < 2:
            continue
        sos = int(sos_positions[-1])
        inputs = prompt[:, :-1]
        targets = prompt[:, 1:]
        logits = processor.model_forward(
            window_kwargs
            | {
                "inputs": raw_frames.unsqueeze(0),
                "decoder_input_ids": inputs,
                "decoder_attention_mask": inputs.ne(tokenizer.pad_id),
            }
        )[0]
        # Prediction at the SOS position is the first output token.
        logits = logits[sos:]
        targets = targets[0, sos:]
        full_log_probs = torch.log_softmax(logits, dim=-1)
        token_nll = -full_log_probs.gather(1, targets[:, None]).squeeze(1)
        token_prob = torch.exp(-token_nll)
        token_rank = (logits > logits.gather(1, targets[:, None])).sum(dim=1).to(torch.float32) + 1

        window_family: dict[str, list[float]] = defaultdict(list)
        for i, target in enumerate(targets.tolist()):
            family = _event_family(tokenizer, target)
            start, end = _family_bounds(tokenizer, target)
            family_logits = logits[i, start:end]
            local = target - start
            family_log_probs = torch.log_softmax(family_logits, dim=-1)
            family_nll = float(-family_log_probs[local])
            family_rank = float((family_logits > family_logits[local]).sum() + 1)
            entropy = float(-(family_log_probs.exp() * family_log_probs).sum())
            by_family[family]["nll"].append(float(token_nll[i]))
            by_family[family]["prob"].append(float(token_prob[i]))
            by_family[family]["rank"].append(float(token_rank[i]))
            by_family[family]["family_nll"].append(family_nll)
            by_family[family]["family_rank"].append(family_rank)
            by_family[family]["family_entropy"].append(entropy)
            window_family[family].append(family_nll)
        windows.append(
            {
                "start_ms": int(frame_time),
                "tokens": int(len(targets)),
                "mean_nll": float(token_nll.mean()),
                "mean_rank": float(token_rank.mean()),
                "family_nll": {k: sum(v) / len(v) for k, v in window_family.items()},
            }
        )

    result = {
        "config": args_cli.config,
        "map": str(args_cli.map),
        "audio": str(args_cli.audio),
        "model_path": inference_args.model_path,
        "windows": windows,
        "families": {
            family: {metric: _summary(values) for metric, values in metrics.items()}
            for family, metrics in by_family.items()
        },
    }
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args_cli.output is not None:
        args_cli.output.parent.mkdir(parents=True, exist_ok=True)
        args_cli.output.write_text(payload, encoding="utf-8")
        print(args_cli.output)
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
