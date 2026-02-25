#!/usr/bin/env python
# train_supervised_actor_6h_continue.py
"""
从已训练 checkpoint 继续训练 TwoStageActor。
加载 actor_epoch_90.pth，再训练 20 个 epoch，保存到新路径。
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

# 复用原训练脚本的逻辑，仅修改 main 入口
if __name__ == "__main__":
    import argparse
    import csv
    import torch
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from datetime import datetime

    import scripts.train.train_supervised_actor_6h_two_stage as train_mod
    from scripts.train.train_supervised_actor_6h_two_stage import (
        set_seed,
        TwoStageActor,
        Actor6hDataset,
        train_epoch,
        evaluate,
        EVAL_TIMES,
        _resolve_weather_cache_root,
        VARIABLES,
        FORECAST_LEAD_TIME_HOURS,
    )
    from src.config import TRAIN_START_DATE, TRAIN_END_DATE

    def _parse_datetime_arg(value, default_value):
        if value is None:
            return default_value
        for fmt in ("%Y%m%d%H", "%Y%m%d"):
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
        raise ValueError(f"Invalid datetime format: {value}. Use YYYYMMDD or YYYYMMDDHH.")

    def parse_args():
        parser = argparse.ArgumentParser(description="Continue TwoStageActor training from checkpoint")
        parser.add_argument("--checkpoint", type=str,
                            default="/data/work/wrm/project/weather-main/output_202602/supervised_actor_6h_two_stage/models/actor_epoch_90.pth",
                            help="Path to checkpoint to load")
        parser.add_argument("--output-dir", type=str,
                            default="./output_202602/supervised_actor_6h_two_stage_cont_20ep",
                            help="New output directory for continued training")
        parser.add_argument("--epochs", type=int, default=20, help="Number of epochs to train")
        parser.add_argument("--batch-size", type=int, default=8)
        parser.add_argument("--lr", type=float, default=1e-4)
        parser.add_argument("--accum-steps", type=int, default=8)
        parser.add_argument("--step-hours", type=int, default=None,
                            help="Default: FORECAST_LEAD_TIME_HOURS (6)")
        parser.add_argument("--max-samples", type=int, default=0)
        parser.add_argument("--eval-interval", type=int, default=1)
        parser.add_argument("--shuffle", action="store_true")
        parser.add_argument("--num-workers", type=int, default=0)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--train-start", type=str, default="2022010800")
        parser.add_argument("--train-end", type=str, default="2022123118")
        parser.add_argument("--weather-cache-dir", type=str, default=None)
        parser.add_argument("--prediction-cache-dir", type=str, default=None)
        return parser.parse_args()

    def main():
        args = parse_args()
        set_seed(args.seed)

        if args.weather_cache_dir:
            train_mod.WEATHER_CACHE_DIR_LOCAL = args.weather_cache_dir
        if args.prediction_cache_dir:
            train_mod.PREDICTION_CACHE_DIR_LOCAL = args.prediction_cache_dir
        prev_weather_dir = train_mod.WEATHER_CACHE_DIR_LOCAL
        _resolve_weather_cache_root()
        if prev_weather_dir != train_mod.WEATHER_CACHE_DIR_LOCAL:
            print(f"[INFO] Weather cache dir fallback: {prev_weather_dir} -> {train_mod.WEATHER_CACHE_DIR_LOCAL}")

        from src.config import DEVICE
        device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

        output_dir = args.output_dir
        models_dir = os.path.join(output_dir, "models")
        logs_dir = os.path.join(output_dir, "logs")
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(logs_dir, exist_ok=True)

        train_start = _parse_datetime_arg(args.train_start, TRAIN_START_DATE)
        train_end = _parse_datetime_arg(args.train_end, TRAIN_END_DATE)

        step_hours = args.step_hours if args.step_hours is not None else FORECAST_LEAD_TIME_HOURS
        train_dataset = Actor6hDataset(
            start_date=train_start,
            end_date=train_end,
            step_hours=step_hours,
            max_samples=args.max_samples,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=args.shuffle,
            num_workers=args.num_workers,
            pin_memory=False,
        )

        model = TwoStageActor().to(device)
        ckpt_path = args.checkpoint
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state, strict=True)
        print(f"[INFO] Loaded checkpoint from {ckpt_path}")

        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        best_metric = float("inf")
        best_epoch = 0
        best_var_rmses = None
        history = []
        eval_metrics_path = os.path.join(logs_dir, "eval_metrics.csv")
        best_metrics_path = os.path.join(logs_dir, "best_eval_metrics.csv")

        if not os.path.exists(eval_metrics_path):
            with open(eval_metrics_path, "w", newline="") as f:
                writer = csv.writer(f)
                header = ["epoch", "eval_overall_rmse"] + [f"eval_rmse_{var}" for var in VARIABLES]
                writer.writerow(header)

        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(
                model, train_loader, optimizer, device,
                accum_steps=args.accum_steps,
            )
            eval_rmse = None
            eval_var_rmses = None
            if args.eval_interval > 0 and epoch % args.eval_interval == 0:
                eval_rmse, eval_var_rmses = evaluate(model, EVAL_TIMES, device)
                metric = eval_rmse
            else:
                metric = train_loss

            history.append((
                epoch,
                train_loss,
                eval_rmse if eval_rmse is not None else "",
                *(eval_var_rmses[var] if eval_var_rmses else "" for var in VARIABLES),
            ))

            if eval_rmse is not None and eval_var_rmses is not None:
                with open(eval_metrics_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    row = [epoch, f"{eval_rmse:.6f}"] + [f"{eval_var_rmses[var]:.6f}" for var in VARIABLES]
                    writer.writerow(row)

            if metric < best_metric:
                best_metric = metric
                best_epoch = epoch
                best_var_rmses = eval_var_rmses
                torch.save(model.state_dict(), os.path.join(models_dir, "best_actor.pth"))
                if eval_rmse is not None and eval_var_rmses is not None:
                    with open(best_metrics_path, "w", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(["best_epoch", "best_overall_rmse"])
                        writer.writerow([best_epoch, f"{best_metric:.6f}"])
                        writer.writerow([])
                        writer.writerow(["variable", "rmse"])
                        for var in VARIABLES:
                            writer.writerow([var, f"{eval_var_rmses[var]:.6f}"])

            if epoch % 5 == 0 or epoch == args.epochs:
                torch.save(model.state_dict(), os.path.join(models_dir, f"actor_epoch_{epoch}.pth"))

            log_msg = f"Epoch {epoch}/{args.epochs} - train_loss={train_loss:.6f}"
            if eval_rmse is not None:
                log_msg += f" - eval_rmse={eval_rmse:.6f}"
                if eval_var_rmses:
                    var_metrics = " ".join([f"{var}={eval_var_rmses[var]:.4f}" for var in VARIABLES])
                    log_msg += f" - {var_metrics}"
            print(log_msg)

        log_path = os.path.join(logs_dir, "training_log.csv")
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["epoch", "train_loss", "eval_rmse"] + [f"eval_rmse_{var}" for var in VARIABLES]
            writer.writerow(header)
            for row in history:
                writer.writerow(row)

        print(f"Done. Logs saved to: {log_path}")
        print(f"Best actor saved to: {os.path.join(models_dir, 'best_actor.pth')}")
        if best_epoch > 0 and best_var_rmses is not None:
            print(f"Best epoch: {best_epoch}, eval_rmse={best_metric:.6f}")

    main()
