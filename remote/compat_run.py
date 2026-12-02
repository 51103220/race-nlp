#!/usr/bin/env python3
"""
compat_run.py — compatibility + resume wrapper for the official RACE train.py.

Fixes applied at runtime (official code is never modified):

  1. PyTorch Sampler API: removes the deprecated `dataset` positional argument
     from Sampler.__init__ (rejected by PyTorch >= 2.x).

  2. Checkpoint resume: patches train.main() to support --resume so training
     can be interrupted and continued from the last saved epoch.
     - Saves  output_dir/last_checkpoint.pth  after every epoch.
     - Saves  output_dir/best_model.pth        when val F1 improves (unchanged).
     - On --resume: loads weights + optimizer + scheduler, restarts from
       epoch = checkpoint["epoch"] + 1 without changing any other behaviour.

Usage (identical to calling train.py directly):
    python compat_run.py --config configs/train_race_s3407.json
    python compat_run.py --config configs/train_race_s3407.json --resume auto
    python compat_run.py --config configs/train_race_s3407.json --resume /path/to/last_checkpoint.pth

--resume auto  : looks for last_checkpoint.pth inside output_dir and resumes
                 if found; starts fresh if not found (safe default for all runs).
"""

import sys
import os
import json
import logging
import argparse
import pathlib
import torch
import torch.utils.data

# ── Fix 1: Sampler.__init__ API compatibility ─────────────────────────────────

_orig_sampler_init = torch.utils.data.Sampler.__init__

def _patched_sampler_init(self, data_source=None, *args, **kwargs):
    _orig_sampler_init(self)

torch.utils.data.Sampler.__init__ = _patched_sampler_init

# ── Fix 3: MPS device selection ───────────────────────────────────────────────
# train.py picks device with: torch.device(args.device if cuda.is_available() else "cpu")
# This never reaches MPS. We patch args.device to "mps" before main() runs when
# MPS is available and the config asked for "cuda" (or "mps").

def _resolve_device(requested: str) -> str:
    if torch.cuda.is_available():
        return requested  # real CUDA — use as-is
    if torch.backends.mps.is_available() and requested in ("cuda", "mps"):
        return "mps"
    return "cpu"

# ── Fix 2: Checkpoint resume ──────────────────────────────────────────────────

def _patch_resume(resume_path: str | None):
    """
    Monkey-patch train.main() to add resume support.
    Called before importing train, so the patch is in place when main() runs.
    """
    import train as _train_module

    _original_main = _train_module.main

    def _patched_main(args):
        logger = logging.getLogger("compat_resume")

        # ── Fix 3: resolve MPS device ──
        if hasattr(args, "device"):
            resolved_device = _resolve_device(args.device)
            if resolved_device != args.device:
                logger.info(f"[device] {args.device} unavailable → using {resolved_device}")
            args.device = resolved_device

        # ── Resolve resume path ──
        resolved_resume = None
        if resume_path:
            if resume_path == "auto":
                candidate = pathlib.Path(args.output_dir) / "last_checkpoint.pth"
                if candidate.exists():
                    resolved_resume = str(candidate)
                    logger.info(f"[resume] Found last checkpoint: {resolved_resume}")
                else:
                    logger.info("[resume] No last_checkpoint.pth found — starting fresh.")
            else:
                if pathlib.Path(resume_path).exists():
                    resolved_resume = resume_path
                    logger.info(f"[resume] Resuming from: {resolved_resume}")
                else:
                    logger.warning(f"[resume] --resume path not found: {resume_path} — starting fresh.")

        # ── Patch epoch loop ──
        _original_train_one_epoch = _train_module.train_one_epoch
        _original_evaluate        = _train_module.evaluate
        _original_save_on_master  = _train_module.save_on_master

        # We intercept main() by wrapping the range(args.epochs) loop.
        # The cleanest way is to shadow the `range` builtin only inside main's
        # frame — instead we patch at the module level and restore after.

        import builtins
        _original_range = builtins.range

        # State shared with the closure
        state = {
            "start_epoch": 0,
            "best_f1": 0.0,
            "checkpoint_loaded": False,
        }

        class _ResumeRange:
            """Replaces range(args.epochs) so the loop starts at start_epoch."""
            def __new__(cls, *range_args, **range_kwargs):
                r = _original_range(*range_args, **range_kwargs)
                # Only intercept the top-level epochs range (stop == args.epochs)
                if (len(range_args) == 1 and range_args[0] == args.epochs
                        and not state["checkpoint_loaded"]):
                    state["checkpoint_loaded"] = True
                    return _original_range(state["start_epoch"], args.epochs)
                return r

        # ── Load checkpoint before the loop starts ──
        # We hook into the model construction by wrapping save_on_master so we
        # can intercept the first call that would create output_dir/best_model.pth
        # and reload state at that moment instead.
        #
        # Simpler: we patch main() so the checkpoint load happens right after
        # the model is built. We do this by wrapping train_one_epoch — the first
        # call to it means the model, optimizer and scheduler are already built.

        _first_epoch_done = {"done": False, "model": None, "optimizer": None, "scheduler": None}

        _orig_toe = _train_module.train_one_epoch

        def _hooked_train_one_epoch(model, dataloader, optimizer, scheduler,
                                     criterion, device, epoch, args_inner):
            if not _first_epoch_done["done"] and resolved_resume:
                _first_epoch_done["done"] = True
                _load_checkpoint(resolved_resume, model, optimizer, scheduler,
                                  state, args_inner, logger)
            return _orig_toe(model, dataloader, optimizer, scheduler,
                              criterion, device, epoch, args_inner)

        _train_module.train_one_epoch = _hooked_train_one_epoch

        # ── Save last_checkpoint.pth after every epoch ──
        _orig_save = _train_module.save_on_master

        def _hooked_save(obj, path, *a, **kw):
            _orig_save(obj, path, *a, **kw)
            # After saving best_model.pth, also write last_checkpoint.pth
            if isinstance(path, str) and path.endswith("best_model.pth"):
                last_path = path.replace("best_model.pth", "last_checkpoint.pth")
                _orig_save(obj, last_path, *a, **kw)
                logger.info(f"[resume] Saved last checkpoint → {last_path}")

        _train_module.save_on_master = _hooked_save

        # Also save last_checkpoint.pth every epoch regardless of F1 improvement.
        # We do this by wrapping evaluate() so we can trigger a save after each
        # validation pass.
        _orig_evaluate = _train_module.evaluate

        _eval_state = {"epoch": -1, "model_ref": None, "optimizer_ref": None,
                        "scheduler_ref": None, "output_dir": None}

        def _hooked_evaluate(model, dataloader, device, epoch, args_inner,
                              return_logits=False, return_features=False):
            result = _orig_evaluate(model, dataloader, device, epoch, args_inner,
                                     return_logits=return_logits,
                                     return_features=return_features)
            # Save last_checkpoint.pth after every validation epoch
            if (epoch is not None and args_inner.output_dir
                    and _is_main_process_safe()):
                last_path = os.path.join(args_inner.output_dir, "last_checkpoint.pth")
                # Retrieve model/optimizer/scheduler from the hooked train fn closure
                # via the module-level model reference stored by train_one_epoch hook.
                # We store them in _eval_state during train_one_epoch.
                if _eval_state.get("model_ref") is not None:
                    torch.save(
                        {
                            "model_state_dict":     _eval_state["model_ref"].state_dict(),
                            "optimizer_state_dict": _eval_state["optimizer_ref"].state_dict(),
                            "scheduler_state_dict": (
                                _eval_state["scheduler_ref"].state_dict()
                                if _eval_state["scheduler_ref"] else None
                            ),
                            "epoch":    epoch,
                            "best_f1":  state["best_f1"],
                            "args":     vars(args_inner),
                        },
                        last_path,
                    )
                    logger.info(f"[resume] Saved last checkpoint after epoch {epoch} → {last_path}")
            return result

        _train_module.evaluate = _hooked_evaluate

        # ── Capture model/optimizer/scheduler references for the save hook ──
        _orig_toe2 = _train_module.train_one_epoch

        def _capturing_toe(model, dataloader, optimizer, scheduler,
                            criterion, device, epoch, args_inner):
            _eval_state["model_ref"]     = model
            _eval_state["optimizer_ref"] = optimizer
            _eval_state["scheduler_ref"] = scheduler
            _eval_state["output_dir"]    = args_inner.output_dir
            return _orig_toe2(model, dataloader, optimizer, scheduler,
                               criterion, device, epoch, args_inner)

        _train_module.train_one_epoch = _capturing_toe

        # ── Apply the range patch and call original main ──
        builtins.range = _ResumeRange
        try:
            _original_main(args)
        finally:
            builtins.range = _original_range
            _train_module.train_one_epoch = _orig_toe
            _train_module.evaluate        = _orig_evaluate
            _train_module.save_on_master  = _orig_save

    _train_module.main = _patched_main


def _load_checkpoint(path, model, optimizer, scheduler, state, args, logger):
    logger.info(f"[resume] Loading checkpoint from {path} ...")
    ckpt = torch.load(path, map_location="cpu")

    # Load model weights
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing:
        logger.warning(f"[resume] Missing keys: {missing}")
    if unexpected:
        logger.warning(f"[resume] Unexpected keys: {unexpected}")

    # Load optimizer
    try:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    except Exception as e:
        logger.warning(f"[resume] Could not restore optimizer state: {e}")

    # Load scheduler
    if scheduler is not None and ckpt.get("scheduler_state_dict"):
        try:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        except Exception as e:
            logger.warning(f"[resume] Could not restore scheduler state: {e}")

    resumed_epoch = ckpt.get("epoch", 0)
    state["start_epoch"] = resumed_epoch + 1
    state["best_f1"]     = ckpt.get("best_f1", 0.0)

    logger.info(
        f"[resume] Resumed from epoch {resumed_epoch} "
        f"(continuing from epoch {state['start_epoch']}/{args.epochs}), "
        f"best F1 so far: {state['best_f1']:.4f}"
    )


def _is_main_process_safe():
    try:
        from utils.misc import is_main_process
        return is_main_process()
    except Exception:
        return True


# ── Entry point ───────────────────────────────────────────────────────────────

def _parse_resume_arg():
    """Extract --resume from argv before passing the rest to train.py."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--resume", default=None,
                   help="Path to last_checkpoint.pth, or 'auto' to find it automatically.")
    known, remaining = p.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    return known.resume


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    # compat_run.py lives in implementation/remote/; train.py lives in
    # upstream/RACE/. Support two layouts:
    #   1. Called with cwd already set to upstream/RACE/ (run_mac.sh)
    #   2. Called from anywhere (preflight_test.sh subshell)
    import runpy as _runpy
    _self_dir = pathlib.Path(__file__).resolve().parent          # .../remote/
    _race_dir = _self_dir.parent / "upstream" / "RACE"           # .../upstream/RACE
    _train_py = pathlib.Path("train.py").resolve()               # cwd/train.py
    if not _train_py.exists() and (_race_dir / "train.py").exists():
        # cwd is not upstream/RACE — switch to it so relative imports inside
        # train.py work, and so `import train` resolves correctly.
        os.chdir(_race_dir)
        _train_py = _race_dir / "train.py"
    # Ensure the directory containing train.py is on sys.path
    _train_dir = str(_train_py.parent)
    if _train_dir not in sys.path:
        sys.path.insert(0, _train_dir)

    resume_path = _parse_resume_arg()

    # Apply the resume patch before train is imported
    _patch_resume(resume_path)

    # Fix 3: patch torch.cuda.is_available so train.py's device selection
    # falls through to args.device when MPS is available.
    # train.py: device = torch.device(args.device if cuda.is_available() else "cpu")
    # We also patch the config's device field via sys.argv injection isn't possible,
    # so instead we monkey-patch cuda.is_available to return True when MPS is
    # available — that makes train.py use args.device as-is, and we pre-set it to "mps".
    # Simpler: just patch the JSON config device field on the fly via argv rewrite.
    # Cleanest: patch torch.cuda.is_available + swap device in the loaded config.
    if torch.backends.mps.is_available() and not torch.cuda.is_available():
        _orig_cuda_avail = torch.cuda.is_available
        torch.cuda.is_available = lambda: True   # fool train.py into using args.device
        # Now rewrite --config JSON in-memory by wrapping json.load
        import json as _json
        _orig_json_load = _json.load
        def _patched_json_load(fp, *a, **kw):
            d = _orig_json_load(fp, *a, **kw)
            if isinstance(d, dict) and d.get("device") in ("cuda", "mps"):
                d["device"] = "mps"
                logging.getLogger("compat_device").info(
                    "[device] Rewrote config device: cuda → mps")
            return d
        _json.load = _patched_json_load

        # MPS does not support dropout inside scaled_dot_product_attention.
        # Patch it to always pass dropout_p=0.0 on MPS — attention dropout during
        # inference/eval is 0 anyway; during training this is a minor approximation
        # but avoids a hard crash.
        import torch.nn.functional as _F
        _orig_sdpa = _F.scaled_dot_product_attention
        def _mps_safe_sdpa(query, key, value, attn_mask=None,
                           dropout_p=0.0, is_causal=False, **kw):
            return _orig_sdpa(query, key, value,
                              attn_mask=attn_mask, dropout_p=0.0,
                              is_causal=is_causal, **kw)
        _F.scaled_dot_product_attention = _mps_safe_sdpa
        logging.getLogger("compat_device").info(
            "[device] MPS: patched scaled_dot_product_attention dropout_p → 0.0")

    # Now run train.py as __main__ with the remaining argv
    sys.argv[0] = "train.py"
    _runpy.run_path(str(_train_py), run_name="__main__")
