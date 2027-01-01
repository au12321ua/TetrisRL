"""拟合价值迭代训练编排：自玩、目标、刻度、更新、快照。"""

from __future__ import annotations

from dataclasses import asdict
import copy
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from tetrisrl.game.rules import PROJECT_RULES
from tetrisrl.learning.fvi.model import BoardValueNet, OPPORTUNITY_ARCH
from tetrisrl.learning.fvi.recovery_metrics import summarize_recovery
from tetrisrl.learning.fvi.config import FVIConfig
from tetrisrl.learning.fvi.rollout import Predictor, ResidentRollout, play_games, default_backend
from tetrisrl.learning.fvi.targets import (
    audit_tetrai_targets, compile_forward, buffer_targets, round_targets, sample_batches, learnable_indices, spatial_target_forward,
)
from tetrisrl.learning.fvi.updates import compile_loss, compiled_loss_cache, run_updates, ema_update
from tetrisrl.learning.fvi.replay import to_device, partition_danger_replay, recent_real_starts
from tetrisrl.learning.fvi.multiheight import (
    MultiHeightRollout, sample_height_batches, mixed_targets, mixed_updates, trim_danger_buffer,
)
from tetrisrl.learning.fvi.checkpoints import (
    save_network, save_checkpoint, load_checkpoint, validate_resume, validate_fork, rewind_checkpoints,
    rng_state, restore_rng, environment, device_tree, run_lock, _atomic,
)
from tetrisrl.learning.fvi.evaluator import reconcile_evaluations
from tetrisrl.experiments.io import write_json
from tetrisrl.learning.runtime import configure_precision
from tetrisrl.native.candidates import MAX_HEIGHT, MAX_WIDTH
from tetrisrl.experiments.provenance import provenance
from tetrisrl.experiments.evaluation import summarize
from tetrisrl.experiments.config import GameConfig


def train_fvi(settings: FVIConfig, config: GameConfig, output, *, device="cuda", on_round=None,
              resume=None, fork_from=None, checkpoint_seconds=300.0, checkpoint_keep=2,
              on_start=None, stop_requested=None):
    """训练、完整续训或分叉；rounds 是累计预算，max_seconds 是本次调用的时间预算。

    on_start 在恢复产物、发布 complete=False 后调用，适合启动独立评估器和日志。
    stop_requested 在轮边界检查；异常或强制退出仍使用上一份已发布的 checkpoint。
    """
    if not math.isfinite(checkpoint_seconds) or checkpoint_seconds < 0:
        raise ValueError("checkpoint_seconds must be finite and nonnegative (0 disables periodic saves)")
    if type(checkpoint_keep) is not int or checkpoint_keep < 1:
        raise ValueError("checkpoint_keep must be a positive integer")
    if resume is not None and fork_from is not None:
        raise ValueError("resume and fork_from are mutually exclusive")
    if settings.arch == OPPORTUNITY_ARCH and config.randomizer != "iid":
        raise ValueError("spatial_geom10q requires iid pieces")
    if settings.piece_target in ("iid_mean", "iid_tetrai8"):
        if settings.piece_target == "iid_tetrai8" and config.width != 10:
            raise ValueError("iid_tetrai8 requires width 10")
        if config.randomizer != "iid" or config.rules != PROJECT_RULES:
            raise ValueError("iid_mean requires iid pieces and project_rules_v2")
        if not 4 <= config.width <= MAX_WIDTH or not 1 <= config.height <= MAX_HEIGHT:
            raise ValueError("iid_mean requires height 1..32 and width 4..16")
    with run_lock(output, "trainer"):
        return _train_fvi(settings, config, output, device=device, on_round=on_round, resume=resume,
                          fork_from=fork_from,
                          checkpoint_seconds=checkpoint_seconds, checkpoint_keep=checkpoint_keep,
                          on_start=on_start, stop_requested=stop_requested)


def _train_fvi(settings, config, output, *, device, on_round, resume, fork_from, checkpoint_seconds,
               checkpoint_keep, on_start, stop_requested):
    output = Path(output)
    if resume is None and (
        output.exists() or any(output.with_suffix(suffix).exists()
                               for suffix in (".snapshots", ".checkpoints", ".last.pt", ".best.pt",
                                              ".best-avg.pt", ".evaluations.json"))
    ):
        raise ValueError("training output already exists; choose a new output or use --resume")
    danger_slots = settings.danger_slot_counts()
    selected = torch.device(device)
    source = provenance()
    runtime = environment(selected, source) | {"candidate_backend": default_backend()}
    parent = resume if resume is not None else fork_from
    state = load_checkpoint(parent) if parent is not None else None
    restored_rng = state["rng"] if state is not None else None
    if resume is not None:
        validate_resume(state, asdict(settings), asdict(config), output, runtime)
    if fork_from is not None:
        validate_fork(state, asdict(settings), asdict(config), output, runtime)
    configure_precision()
    torch.manual_seed(settings.seed)
    torch.set_num_threads(1)
    network = BoardValueNet(settings.arch, config.height, config.width, settings.plane_set, settings.gamma,
                            config.rules, token_width=settings.token_width).to(selected)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate_at(0), fused=selected.type == "cuda")
    generator = torch.Generator(device=selected).manual_seed(settings.seed + 1)
    predictor = Predictor(network, selected)
    target_network = None
    if settings.target_ema is not None:
        target_network = copy.deepcopy(network).eval()
    average_network = average_predictor = None
    if settings.average_tau is not None:
        average_network = copy.deepcopy(network).eval()
        average_predictor = Predictor(average_network, selected)
    snapshot_dir = output.with_suffix(".snapshots")
    best_path, last_path = output.with_suffix(".best.pt"), output.with_suffix(".last.pt")
    started = perf_counter()
    report = {"schema_version": 1, "algorithm": "afterstate-board-fitted-value-iteration", "complete": False,
              "config": asdict(config), "training": asdict(settings), "network": network.spec(),
              "information": "board + current piece only", "device": str(selected),
              "gpu": torch.cuda.get_device_name(selected) if selected.type == "cuda" else None,
              "torch": str(torch.__version__), "precision": "float32; TF32 disabled; deterministic cuDNN",
              "provenance": source, "rounds": [], "validations": [], "selection": None,
              "totals": {"games": 0, "transitions": 0, "candidate_boards": 0, "updates": 0,
                         "rollout_seconds": 0.0, "target_seconds": 0.0, "update_seconds": 0.0,
                         "validation_seconds": 0.0}}
    buffer = []  # 每轮一个设备字典，FIFO
    initial_starts = {height: {} for height in danger_slots}
    completed, previous_elapsed = 0, 0.0
    if state is not None:
        network.load_state_dict(state["online"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["sampling_rng"])
        if target_network is not None:
            target_network.load_state_dict(state["target"])
        if average_network is not None:
            average_network.load_state_dict(state["average"])
        completed = state["round"]
        if fork_from is not None:
            entry = state["checkpoint"]
            report["parent_checkpoint"] = {"path": entry["path"], "sha256": entry["sha256"], "round": completed,
                                           "environment": state["environment"]}
        if fork_from is not None and danger_slots:
            real_quota = max(1, settings.danger_start_capacity // 3)
            for block in state["buffer"]:
                height = block["x"].shape[-1]
                if height in danger_slots:
                    for shard in partition_danger_replay(block, settings.danger_headroom):
                        if shard["danger"]:
                            boards = initial_starts[height]
                            for rows in recent_real_starts(shard, real_quota):
                                boards.pop(rows, None)
                                boards[rows] = None
                            while len(boards) > real_quota:
                                del boards[next(iter(boards))]
                        buffer.append(device_tree(shard, selected))
                else:
                    buffer.append(device_tree(block, selected))
            buffer = trim_danger_buffer(buffer, settings)
        else:
            buffer = device_tree(state["buffer"], selected)
    if resume is not None:
        report = copy.deepcopy(state["report"])
        report["training"] = asdict(settings)
        for entry in report["rounds"]:
            entry.setdefault("batch_size", settings.batch_size)
        report["checkpoint"] = state["checkpoint"]
        report["complete"] = False
        previous_elapsed = report["elapsed_seconds"]
        counters = state["inference"]
        predictor.calls, predictor.boards, predictor.seconds = counters["calls"], counters["boards"], counters["seconds"]
    totals = report["totals"]

    def elapsed():
        return previous_elapsed + perf_counter() - started

    cap_config = GameConfig(config.height, config.width, config.randomizer, settings.validation_cap, config.rules)

    def validate_one(round_index, source, net, key, path):
        """验证一个网络；成绩超过 report[key] 的记录时保存为 path。"""
        episodes, _, timing = play_games(source, settings.validation_seeds(), cap_config, batch_games=128)
        summary = summarize(episodes)
        totals["validation_seconds"] += timing["elapsed_seconds"]
        if report.get(key) is None or summary["lines_mean"] > report[key]["summary"]["lines_mean"]:
            sha = save_network(net, path)
            report[key] = {"round": round_index, "summary": summary, "path": str(path), "sha256": sha,
                           "episodes": [asdict(e) for e in episodes]}
        return summary, timing["elapsed_seconds"]

    def validate(round_index):
        network.eval()
        if settings.validation == "external":  # 只存快照；成绩与最佳检查点由独立评估进程给出
            entry = {"round": round_index, "elapsed_seconds": elapsed(),
                     "snapshot": save_network(network, snapshot_dir / f"online-{round_index:06d}.pt")}
            if average_network is not None:
                entry["average_snapshot"] = save_network(average_network,
                                                         snapshot_dir / f"average-{round_index:06d}.pt")
            report["validations"].append(entry)
            return entry
        summary, seconds = validate_one(round_index, predictor, network, "selection", best_path)
        entry = {"round": round_index, "summary": summary, "seconds": seconds,
                 "elapsed_seconds": elapsed()}
        if average_network is not None:
            entry["average"], entry["average_seconds"] = validate_one(
                round_index, average_predictor, average_network, "average_selection", output.with_suffix(".best-avg.pt"))
        if settings.snapshots:
            entry["snapshot"] = save_network(network, snapshot_dir / f"online-{round_index:06d}.pt")
            if average_network is not None:
                entry["average_snapshot"] = save_network(average_network,
                                                         snapshot_dir / f"average-{round_index:06d}.pt")
        report["validations"].append(entry)
        return entry

    seeds = iter(settings.rollout_seeds()[completed * settings.games_per_round:])
    frozen = target_network or network
    target_forward = None if settings.target_forward == "standard" else spatial_target_forward(frozen, settings.target_forward)
    if settings.compile:
        target_forward = compile_forward(target_forward or frozen)
    compiled_loss = compile_loss(network, settings.loss) if settings.compile else None
    loss_cache = compiled_loss_cache(settings)
    resident = None
    if settings.rollout_mode == "steps":
        resident = (MultiHeightRollout(config, settings.heights(), settings.rollout_slots, settings.rollout_seeds(),
                                       settings.seed, state["resident"] if state is not None else None,
                                       danger_settings=settings)
                    if settings.train_heights else
                    ResidentRollout.from_state_dict(config, settings.rollout_seeds(), settings.seed, state["resident"])
                    if state is not None else
                    ResidentRollout(config, settings.rollout_slots, settings.rollout_seeds(), settings.seed))
    if settings.gate_slots:
        report["gate_starts_sha256"] = resident.groups[20].gate.sha256
        if settings.gate_mid_starts:
            report["gate_mid_starts_sha256"] = resident.groups[20].gate.mid_sha256
        if settings.gate_multi_starts:
            report["gate_multi_starts_sha256"] = {str(h): group.gate.sha256
                                                  for h, group in resident.groups.items() if group.gate and h != 20}
    if fork_from is not None:
        for height, boards in initial_starts.items():
            for rows in boards:
                resident.groups[height].danger.add("replay", rows)
    if resume is not None:
        with run_lock(output, "evaluator"):
            reconcile_evaluations(output, report,
                                  before_cleanup=lambda: rewind_checkpoints(output, state["checkpoint"]))
            for suffix, data in state["best_models"].items():
                _atomic(output.with_suffix(suffix), lambda stream, data=data: stream.write(data))
            report["last_model"] = {"round": completed, "path": str(last_path),
                                    "sha256": save_network(network, last_path)}
            report.pop("development_comparison", None)
            report["sessions"] = report.get("sessions", []) + [{"start_round": completed,
                "target_rounds": settings.rounds, "max_seconds": settings.max_seconds, "provenance": source}]
            write_json(output, report)
    else:
        validate(completed)
        report["sessions"] = [{"start_round": completed, "target_rounds": settings.rounds,
                               "max_seconds": settings.max_seconds, "provenance": source}]
        write_json(output, report)
    state = None
    if on_start:
        on_start(completed)
    if restored_rng is not None:
        restore_rng(restored_rng, selected)

    def checkpoint():
        report["elapsed_seconds"] = elapsed()
        report["inference"] = {"calls": predictor.calls, "boards": predictor.boards, "seconds": predictor.seconds}
        best_models = {}
        if settings.validation == "inline":
            for key, suffix in (("selection", ".best.pt"), ("average_selection", ".best-avg.pt")):
                if report.get(key) is not None:
                    best_models[suffix] = output.with_suffix(suffix).read_bytes()
        payload = {"output": str(output.resolve()), "round": completed,
                   "training": asdict(settings), "config": asdict(config), "environment": runtime,
                   "online": network.state_dict(), "target": target_network.state_dict() if target_network else None,
                   "average": average_network.state_dict() if average_network else None,
                   "optimizer": optimizer.state_dict(), "sampling_rng": generator.get_state(),
                   "rng": rng_state(selected), "buffer": buffer,
                   "resident": resident.state_dict() if resident else None,
                   "inference": report["inference"], "report": report, "best_models": best_models}
        report["checkpoint"] = save_checkpoint(output, payload, keep=checkpoint_keep)
        report["elapsed_seconds"] = elapsed()
        write_json(output, report)

    last_checkpoint = perf_counter()
    report["stop_reason"] = "round_limit"
    for round_index in range(completed + 1, settings.rounds + 1):
        if stop_requested is not None and stop_requested():
            report["stop_reason"] = "requested"
            break
        if settings.max_seconds is not None and perf_counter() - started >= settings.max_seconds:
            report["stop_reason"] = "time_limit"
            break
        network.eval()
        epsilon = settings.epsilon_at(round_index - 1)
        learning_rate, batch_size = settings.update_parameters_at(round_index - 1)
        inference_before = predictor.seconds
        if resident is not None:
            episodes, data, timing = resident.collect(predictor, settings.slot_steps, epsilon)
        else:
            round_seeds = [next(seeds) for _ in range(settings.games_per_round)]
            episodes, data, timing = play_games(predictor, round_seeds, config, epsilon=epsilon,
                                                policy_seed=settings.seed, collect=True)
        chunks = data if settings.train_heights else [data]
        if settings.piece_target == "iid_tetrai8":
            from tetrisrl.native.heuristic import tetrai_top8
            for d in chunks:
                d["tetrai_top8"] = tetrai_top8(d["x"][:, 0], runtime["candidate_backend"])
        transitions = sum(len(d["x"]) for d in chunks)
        totals["rollout_seconds"] += timing["elapsed_seconds"]
        totals["games"] += len(episodes)
        totals["transitions"] += transitions
        totals["candidate_boards"] += sum(len(d["cand"]) for d in chunks)
        if danger_slots:
            for d in chunks:
                height = d["x"].shape[-1]
                if height in danger_slots:
                    shards = partition_danger_replay(to_device(d, "cpu"), settings.danger_headroom)
                    timing["heights"][str(height)]["danger_collected"] = sum(
                        len(shard["x"]) for shard in shards if shard["danger"])
                    buffer.extend(device_tree(shard, selected) for shard in shards)
                else:
                    buffer.append(to_device(d, selected))
            buffer = trim_danger_buffer(buffer, settings)
        else:
            buffer.extend(to_device(d, selected) for d in chunks)
            group_size = len(chunks)
            while sum(len(b["x"]) for b in buffer) > settings.buffer_capacity and len(buffer) > group_size:
                del buffer[:group_size]
        # 用冻结网络计算目标：sampled 只算本轮更新会抽到的转移，full 重算全池
        t0 = perf_counter()
        size = sum(len(b["x"]) for b in buffer)
        danger_stats = {}
        batches = (sample_height_batches(buffer, settings, generator, selected, round_index - 1,
                                         danger_stats=danger_stats, batch_size=batch_size)
                   if settings.train_heights else sample_batches(size, settings, generator, selected,
                                                                  learnable_indices(buffer), batch_size=batch_size))
        height_stats = None
        if settings.train_heights:
            batch_targets, targets, x, height_stats = mixed_targets(
                frozen, buffer, batches, settings.target_mode, target_forward, piece_target=settings.piece_target)
        elif settings.n_step == 1:
            batch_targets, targets, x = round_targets(
                frozen, buffer, batches, settings.target_mode, target_forward, piece_target=settings.piece_target)
        else:
            full, x = buffer_targets(frozen, buffer, settings.n_step)
            batch_targets, targets = full[batches], full
        target_seconds = perf_counter() - t0
        totals["target_seconds"] += target_seconds
        if settings.gate_slots:
            from tetrisrl.learning.fvi.gate_metrics import gate_metrics
            for h, group in resident.groups.items():
                if group.gate:
                    blocks = [b for b in buffer if b["x"].shape[-1] == h]
                    height_stats[str(h)]["gate_metrics"] = gate_metrics(
                        network, blocks, x[h], batches[h], batch_targets[h], levels=tuple(group.gate.rows))
        target_mean = float(targets.mean())
        target_std = float(targets.std()) if len(targets) > 1 else 1.0
        audit = None
        if settings.piece_target == "iid_tetrai8" and (round_index == 1 or round_index % settings.validate_every == 0):
            audit = audit_tetrai_targets(frozen, chunks, target_forward, round_index,
                                         backend=runtime["candidate_backend"])
        stats_check = None
        if settings.target_mode == "sampled" and settings.full_stats_every and \
                round_index % settings.full_stats_every == 0:
            full, _ = buffer_targets(frozen, buffer, piece_target=settings.piece_target)
            unique = torch.unique(batches)
            stats_check = {"full_mean": float(full.mean()), "full_std": float(full.std()) if len(full) > 1 else 1.0,
                           "sampled_count": len(targets),
                           "max_abs_difference": float((full[unique] - targets).abs().max())}
        if settings.rescale:
            network.rescale(target_mean, max(target_std, 1.0))
        # 小批量更新
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        t0 = perf_counter()
        update = mixed_updates if settings.train_heights else run_updates
        with loss_cache:
            loss_value = update(network, optimizer, x, batches, batch_targets, settings, compiled_loss)
        update_seconds = perf_counter() - t0
        totals["update_seconds"] += update_seconds
        totals["updates"] += settings.updates_per_round
        if target_network is not None:
            ema_update(target_network, network, settings.target_ema)
        if average_network is not None:
            ema_update(average_network, network, settings.average_tau)
        if not np.isfinite(loss_value):
            raise ValueError("non-finite loss")
        summary = summarize(episodes) if episodes else {}
        # steps 模式下本轮结束的局偏向短局，train_lines_mean 只描述这些局；lines_per_piece 才反映本轮整体
        entry = {"round": round_index, "epsilon": epsilon, "train_lines_mean": summary.get("lines_mean"),
                 "train_pieces_mean": summary.get("pieces_mean"), "games_finished": len(episodes),
                 "lines_per_piece": sum(float(d["x_reward"].sum()) for d in chunks) / max(transitions, 1),
                 "transitions": transitions, "buffer": size, "target_mean": target_mean,
                 "target_std": target_std, "targets_computed": len(targets), "loss": loss_value,
                 "learning_rate": learning_rate, "batch_size": batch_size,
                 "rollout_seconds": timing["elapsed_seconds"],
                 "seconds": {"rollout": timing["elapsed_seconds"],
                             "candidate_generation": timing["candidate_generation_seconds"],
                             "inference": predictor.seconds - inference_before,
                             "targets": target_seconds, "updates": update_seconds},
                 "elapsed_seconds": elapsed()}
        if audit is not None:
            entry["shortlist_audit"] = audit
        if stats_check is not None:
            entry["full_stats_check"] = stats_check
        if height_stats is not None:
            entry["heights"] = {h: timing["heights"][h] | stats for h, stats in height_stats.items()}
            for height, stats in danger_stats.items():
                entry["heights"][height]["danger_replay"] = stats
        report["rounds"].append(entry)
        window = settings.recovery_window
        if window and len(report["rounds"]) % window == 0:
            recent = report["rounds"][-window:]
            entry["recovery_window"] = {
                h: summarize_recovery([r["heights"][h]["recovery"] for r in recent])
                for h in entry["heights"]}
        completed = round_index
        if round_index % settings.validate_every == 0:
            validation = validate(round_index)
            if "summary" in validation:
                entry["validation"] = validation["summary"]["lines_mean"]
            if "average" in validation:
                entry["validation_average"] = validation["average"]["lines_mean"]
            report["last_model"] = {"round": round_index, "path": str(last_path),
                                    "sha256": save_network(network, last_path)}
            report["elapsed_seconds"] = elapsed()
            write_json(output, report)
        elif settings.average_every_round:
            report["validations"].append({"round": round_index, "elapsed_seconds": elapsed(),
                "average_snapshot": save_network(average_network, snapshot_dir / f"average-{round_index:06d}.pt")})
            if len(report["rounds"]) == 1 or "recovery_window" in entry:
                report["elapsed_seconds"] = elapsed()
                write_json(output, report)
        if on_round:
            on_round(entry)
        if checkpoint_seconds and perf_counter() - last_checkpoint >= checkpoint_seconds:
            checkpoint()
            last_checkpoint = perf_counter()
    if report["validations"][-1]["round"] != completed:
        validate(completed)
    if report.get("last_model", {}).get("round") != completed:
        report["last_model"] = {"round": completed, "path": str(last_path),
                                "sha256": save_network(network, last_path)}
    report["complete"] = True
    report["elapsed_seconds"] = elapsed()
    report["inference"] = {"calls": predictor.calls, "boards": predictor.boards, "seconds": predictor.seconds}
    report["peak_device_memory_bytes"] = (torch.cuda.max_memory_allocated(selected)
                                          if selected.type == "cuda" else None)
    checkpoint()
    return report
