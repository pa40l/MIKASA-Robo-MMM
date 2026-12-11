"""Key-moment stills of the three zone tasks, for showing the environments. CPU, no planner.

Every moment is a state set directly: the robot docked at a station with its head aimed
at the workspace, the props posed as they stand at that point of a solved episode, the
task's flags (adds counted, lamp) set as its own `evaluate()` would have set them. Goal
moments are then stepped `hold_steps + 2` times holding still, and the task's success
flag is printed, so a goal still is also a check of the success predicate.

Each moment is rendered from four cameras: the room overview, a close-up of the station
in play, and both head cameras (the policy's views, rendered here at ``--head-res``; the
policy itself gets 256x256). Per task a captioned contact sheet is written too.

Usage, from the repo root with any interpreter that renders ManiSkill 3.0.x on CPU
(``course/.venv-cpu`` on the Mac):

    PYTHONPATH=. python tools/zone_tasks/render_key_moments.py --out ../three-tasks-renders
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.structs.pose import Pose
from PIL import Image, ImageDraw, ImageFont

from my_scenes.interrupted_cooking import SPICES, InterruptedCookingTask
from my_scenes.inventory_restock import PRODUCTS, InventoryRestockTask
from my_scenes.mirror_assembly import COLORS, MirrorAssemblyTask, mirror_slot
from planners.oracle.head_tracking import HeadTracker

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
HEADS = ("left_base_camera_link", "right_base_camera_link")
#: Captions per room: station -> (name, "on it", "to it", "at it", extra). Set in main().
PLACES = {
    "kitchen102": {"table": ("обеденный стол", "на обеденном столе", "к обеденному столу", "у обеденного стола",
                             "у робота за спиной"),
                   "counter": ("столешница", "на столешнице", "к столешнице", "у столешницы", "на фартуке")},
    "apt0": {"table": ("консольный столик", "на столике в гостиной", "в гостиную", "в гостиной",
                       "за углом стены, со стойки не видно"),
             "counter": ("кухонная стойка", "на кухонной стойке", "на кухню", "на кухне", "на стене над стойкой")},
    "store": {"table": ("выставочный стол", "на выставочном столе", "к выставочному столу", "у выставочного стола",
                        "за рядом стеллажей, от прилавка не видно"),
              "counter": ("упаковочный прилавок", "на прилавке", "к прилавку", "у прилавка",
                          "на задней панели прилавка"),
              "shelf": ("стеллаж", "на стеллаже", "к стеллажу", "на стеллаже у южной стены", "")},
    "hssd": {"table": ("комод", "на комоде в спальне", "в спальню", "в спальне",
                       "в спальне за стеной, с кухни не видно"),
             "counter": ("кухонная столешница", "на кухонной столешнице", "на кухню", "на кухне",
                         "на стене над столешницей")},
    "galley": {"table": ("столешница напротив", "на столешнице напротив", "к столешнице напротив",
                         "у столешницы напротив", "у робота за спиной"),
               "counter": ("столешница у плиты", "на столешнице у плиты", "к плите", "у плиты",
                           "на стене над столешницей")},
}
PLACE = PLACES["kitchen102"]


# ------------------------------------------------------------------ cameras --

def with_cameras(cls, overview_res, close_res):
    """`cls` with extra human-render cameras: overview, per-station close-ups, recipe wall."""

    class Render(cls):
        @property
        def _default_human_render_camera_configs(self):
            W, H = self.zone_scene.overview_size or overview_res
            cw, ch = close_res
            zs = self.zone_scene
            cams = [CameraConfig("overview", zs.overview_pose(), W, H, zs.overview_fov, zs.overview_near, 100)]
            for st in self.stations:
                # Nearly top-down onto the workspace, in front of the robot's head; on a
                # shelf (a board 0.345 m above) from the front, just under the next board.
                eye = self.station_point(st, 0.0, 0.04, 0.95)
                target = self.station_point(st, 0.0, 0.30, 0.0)
                fov = 0.85
                if st == "shelf":  # wide enough for all three sections (+/-0.65 m)
                    eye = self.station_point(st, 0.0, -0.40, 0.31)
                    target = self.station_point(st, 0.0, 0.16, 0.02)
                    fov = 1.55
                cams.append(CameraConfig(f"{st}_top", sapien_utils.look_at(eye=eye, target=target), cw, ch, fov,
                                         0.01, 100))
                # Oblique view from the robot's right, robot and workspace together.
                eye = self.station_point(st, 1.05, -0.95, 0.75)
                target = self.station_point(st, -0.05, -0.15, 0.05)
                cams.append(CameraConfig(f"{st}_side", sapien_utils.look_at(eye=eye, target=target), cw, ch, 0.9,
                                         0.01, 100))
            # The wall behind the counter: recipe cards and the lamp bar over them.
            back = self.stations["counter"].get("back") or 0.60
            wall = self.station_point("counter", 0.05, back, 0.30)
            # From the robot's right, over the counter (straight on, the camera sits in the head).
            eye = self.station_point("counter", 0.42, 0.02, 0.52)
            cams.append(CameraConfig("wall", sapien_utils.look_at(eye=eye, target=wall), cw, ch, 0.95, 0.01, 100))
            return cams

    Render.__name__ = f"Render{cls.__name__}"
    return Render


def make_env(cls, args):
    Render = with_cameras(cls, (args.overview_w, args.overview_h), (args.close_w, args.close_h))
    return Render(scene_idx=0, zone_scene=args.scene, sim_backend="cpu", render_backend="cpu", obs_mode="rgb", control_mode="pd_joint_pos",
                  sim_config={"control_freq": 20, "sim_freq": 100}, render_mode="rgb_array",
                  sensor_configs=dict(width=args.head_res, height=args.head_res))


# -------------------------------------------------------------------- robot --

def dock(env, station, look_at_point):
    """Robot at `station`'s dock in its rest pose, head aimed at `look_at_point`."""
    robot = env.agent.robot
    robot.set_qpos(env.agent.keyframes["rest"].qpos)
    robot.set_pose(Pose.create(torch.as_tensor(env.dock_pose(station)[None], dtype=torch.float32)))
    robot.set_qvel(torch.zeros_like(robot.get_qvel()))
    tracker = HeadTracker(env.agent, timestep=0.05)
    tracker.target = np.asarray(look_at_point, dtype=float)
    q = robot.get_qpos().clone()
    q[0, tracker.indices] = torch.as_tensor(tracker.desired(), dtype=q.dtype)
    robot.set_qpos(q)


def hold_action(env):
    """13-d pd_joint_pos action holding the robot where it stands."""
    q = env.agent.robot.get_qpos()[0].cpu().numpy()
    names = [j.name for j in env.agent.robot.get_active_joints()]
    arm = ["shoulder_pan_joint", "shoulder_lift_joint", "upperarm_roll_joint", "elbow_flex_joint",
           "forearm_roll_joint", "wrist_flex_joint", "wrist_roll_joint"]
    a = np.zeros(13, dtype=np.float32)
    for i, n in enumerate(arm):
        a[i] = q[names.index(n)]
    a[7] = 1.0
    a[8] = q[names.index("head_pan_joint")]
    a[9] = q[names.index("head_tilt_joint")]
    a[10] = q[names.index("torso_lift_joint")]
    return a


def settle(env, steps):
    a = hold_action(env)
    info = {}
    for _ in range(steps):
        _, _, _, _, info = env.step(a)
    return info


def place(actor, p, q=None):
    p = torch.as_tensor(np.asarray(p, dtype=np.float32)[None])
    q = actor.pose.q if q is None else torch.as_tensor(np.asarray(q, dtype=np.float32)[None])
    actor.set_pose(Pose.create_from_pq(p=p, q=q))
    actor.set_linear_velocity(torch.zeros((1, 3)))
    actor.set_angular_velocity(torch.zeros((1, 3)))


def flags(info, keys):
    out = {}
    for k in keys:
        if k in info:
            v = info[k]
            v = v[0] if hasattr(v, "shape") and v.ndim else v
            out[k] = v.item() if hasattr(v, "item") else v
    return out


# ------------------------------------------------------------------- render --

def shoot(env, cams=None):
    """{name: HxWx3 uint8} for the human cameras (all by default) and both head cameras."""
    out = {}
    for name in cams or list(env._human_render_cameras):
        img = env.render_rgb_array(camera_name=name)
        out[name] = np.asarray(img[0].cpu())
    obs = env.get_obs()
    for uid in HEADS:
        out[uid] = np.asarray(obs["sensor_data"][uid]["rgb"][0].cpu())
    return out


def save_moment(out_dir, task, slug, images):
    d = out_dir / task
    d.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, img in images.items():
        p = d / f"{slug}__{name}.png"
        Image.fromarray(img).save(p)
        paths[name] = p
    return paths


def contact_sheet(path, title, rows, tile_h=330):
    """rows: [(caption, [img, ...])]; every image scaled to `tile_h` high."""
    font = ImageFont.truetype(FONT, 22)
    bold = ImageFont.truetype(FONT_BOLD, 30)
    gap, cap_h, top = 8, 40, 56
    scaled = []
    for cap, imgs in rows:
        tiles = [Image.fromarray(i).resize((round(i.shape[1] * tile_h / i.shape[0]), tile_h), Image.LANCZOS)
                 for i in imgs]
        scaled.append((cap, tiles))
    width = max(sum(t.width for t in tiles) + gap * (len(tiles) + 1) for _, tiles in scaled)
    height = top + sum(cap_h + tile_h + gap for _ in scaled) + gap
    sheet = Image.new("RGB", (width, height), (250, 250, 248))
    draw = ImageDraw.Draw(sheet)
    draw.text((gap + 4, 12), title, fill=(20, 20, 20), font=bold)
    y = top
    for cap, tiles in scaled:
        draw.text((gap + 4, y + 8), cap, fill=(30, 30, 30), font=font)
        y += cap_h
        x = gap
        for t in tiles:
            sheet.paste(t, (x, y))
            x += t.width + gap
        y += tile_h + gap
    sheet.save(path)


# -------------------------------------------------------------------- tasks --

def mirror(args, out):
    env = make_env(MirrorAssemblyTask, args)
    env.reset(seed=args.mirror_seed)
    model = env.model_slot()[0].tolist()
    target = mirror_slot(env.model_slot())[0].tolist()
    side = ("слева", "посередине", "справа")
    log = dict(seed=args.mirror_seed, model={c: side[s] for c, s in zip(COLORS, model)},
               mirror={c: side[s] for c, s in zip(COLORS, target)})
    model_c = env.model_slots_pos[1].cpu().numpy()
    build_c = env.build_slots_pos[1].cpu().numpy()
    rows, moments = [], []

    dock(env, "table", model_c)
    imgs = shoot(env)
    moments.append(("1_cue_model", imgs, dict(cue_in_view=bool(env.cue_in_view(env._cue_points())[0]))))
    rows.append((f"1. Образец {PLACE['table'][1]} (робот стоит перед ним): красный — {side[model[0]]}, "
                 f"синий — {side[model[1]]}", [imgs["overview"], imgs["table_side"], imgs["table_top"], imgs[HEADS[0]], imgs[HEADS[1]]]))

    dock(env, "counter", build_c)
    imgs = shoot(env)
    moments.append(("2_build_zone", imgs, dict(cue_in_view=bool(env.cue_in_view(env._cue_points())[0]))))
    rows.append((f"2. Робот уехал {PLACE['counter'][2]}: пустая доска и два кубика, образца в камерах нет",
                 [imgs["overview"], imgs["counter_side"], imgs["counter_top"], imgs[HEADS[0]], imgs[HEADS[1]]]))

    top = env._board_top["counter"] + env.cfg.block_half + 0.0005
    yaw = env.station_yaw("counter")
    q = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    for slots, slug, cap in ((target, "3_goal_mirror", "3. Цель: зеркальная копия (лево ↔ право)"),
                             (model, "4_wrong_copy", "4. Ошибка: прямая копия вместо зеркальной")):
        for i, blk in enumerate(env.blocks):
            p = env.build_slots_pos[slots[i]].cpu().numpy().copy()
            p[2] = top
            place(blk, p, q)
        info = settle(env, env.cfg.hold_steps + 2)
        f = flags(info, ("success", "blocks_on_mirror", "copied_not_mirrored", "left_zone", "cue_revisited"))
        imgs = shoot(env)
        moments.append((slug, imgs, f))
        verdict = "success" if f.get("success") else "провал"
        rows.append((f"{cap}  →  {verdict}", [imgs["overview"], imgs["counter_side"], imgs["counter_top"], imgs[HEADS[0]],
                                                imgs[HEADS[1]]]))
    env.close()
    return finish(out, "mirror_assembly", "MirrorAssembly — собрать зеркальную копию (шанс угадать 1/6)",
                  rows, moments, log)


def restock(args, out):
    env = make_env(InventoryRestockTask, args)
    env.reset(seed=args.restock_seed)
    counts = env.counts[0].tolist()
    t = int(env.target_type()[0])
    log = dict(seed=args.restock_seed, counts={PRODUCTS[k]: counts[k] for k in range(len(PRODUCTS))},
               target=PRODUCTS[t], sections=[PRODUCTS[k] for k in env.section_type[0].tolist()])
    shelf_c = env.section_pos[1].cpu().numpy()
    tray_c = env.storage_pos[1].cpu().numpy()
    rows, moments = [], []
    s = env.shelf_station
    if env.real_products:
        names_ru = {"can": "банок Coca-Cola", "box": "пакетов сока", "tin": "банок супа Campbell's"}
    else:
        names_ru = {"can": "красных банок", "box": "жёлтых коробок", "tin": "синих жестянок"}
    shelf_txt = ", ".join(f"{names_ru[PRODUCTS[k]]} {counts[k]}" for k in range(len(PRODUCTS)))

    dock(env, s, shelf_c)
    imgs = shoot(env)
    moments.append(("1_cue_shelf", imgs, dict(cue_in_view=bool(env.cue_in_view(env._cue_points())[0]))))
    rows.append((f"1. Полка {PLACE[s][3]}: {shelf_txt}", [imgs["overview"], imgs[f"{s}_side"], imgs[f"{s}_top"],
                                                      imgs[HEADS[0]], imgs[HEADS[1]]]))

    dock(env, "table", tray_c)
    imgs = shoot(env)
    moments.append(("2_storage", imgs, dict(cue_in_view=bool(env.cue_in_view(env._cue_points())[0]))))
    rows.append((f"2. Склад {PLACE['table'][1]}: по одной штуке каждого типа, полки в камерах нет",
                 [imgs["overview"], imgs["table_side"], imgs["table_top"], imgs[HEADS[0]], imgs[HEADS[1]]]))

    dock(env, s, shelf_c)
    sec = int(env.target_section()[0])
    right = env.station_right(s)
    p = env.section_pos[sec].cpu().numpy() + right * (counts[t] - (env.cfg.max_units - 1) / 2) * env.cfg.unit_pitch
    p = p.astype(np.float32)
    p[2] = env.stations[s]["top"] + float(env._half_h[t]) + 0.0005
    yaw = env.station_yaw(s)
    place(env.items[t], p, [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    info = settle(env, env.cfg.hold_steps + 2)
    f = flags(info, ("success", "picked", "wrong_item", "shelf_disturbed", "restocked_in_section", "left_zone",
                     "cue_revisited"))
    imgs = shoot(env)
    moments.append(("3_goal_restocked", imgs, f))
    rows.append((f"3. Цель: самый редкий товар ({names_ru[PRODUCTS[t]]}) поставлен в свою секцию  →  "
                 f"{'success' if f.get('success') else 'провал'}",
                 [imgs["overview"], imgs[f"{s}_side"], imgs[f"{s}_top"], imgs[HEADS[0]], imgs[HEADS[1]]]))
    env.close()
    return finish(out, "inventory_restock", "InventoryRestock — пополнить самый редкий товар (шанс угадать 1/3)",
                  rows, moments, log)


def cooking(args, out):
    env = make_env(InterruptedCookingTask, args)
    env.reset(seed=args.cooking_seed)
    recipe = env.recipe[0].tolist()
    m = int(env.interrupt_at[0])
    ru = {"paprika": "паприка", "turmeric": "куркума", "basil": "базилик"}
    log = dict(seed=args.cooking_seed, recipe=[SPICES[j] for j in recipe], interrupt_after=m)
    rec_txt = " → ".join(f"{k + 1}:{ru[SPICES[j]]}" for k, j in enumerate(recipe))
    work = env.station_point("counter", 0.0, 0.25, 0.10)
    cards = env.card_home.cpu().numpy().mean(axis=0)
    cup_p = env.cup.pose.p[0].cpu().numpy()
    rows, moments = [], []

    dock(env, "counter", work)
    imgs = shoot(env)
    moments.append(("1_recipe", imgs, {}))
    rows.append((f"1. Рецепт {PLACE['counter'][4]}: {rec_txt}; кастрюля, три банки, лампа выключена",
                 [imgs["wall"], imgs["counter_side"], imgs["counter_top"], imgs[HEADS[0]], imgs[HEADS[1]]]))

    # After m adds the lamp lights: the task's own counters, then its lamp switch.
    env.n_events[:] = m
    env.events[0, :m] = torch.as_tensor(recipe[:m])
    env._show_lamp()
    dock(env, "counter", cards)
    imgs = shoot(env)
    moments.append(("2_lamp_on", imgs, dict(n_events=m, lamp_on=bool(env.lamp_is_on()[0]))))
    rows.append((f"2. После {m} добавлений загорается лампа: прервать рецепт, принести чашку",
                 [imgs["wall"], imgs["counter_side"], imgs["counter_top"], imgs[HEADS[0]], imgs[HEADS[1]]]))

    dock(env, "table", cup_p)
    imgs = shoot(env)
    moments.append(("3_errand_cup", imgs, {}))
    rows.append((f"3. Поручение: чашка {PLACE['table'][1]}, {PLACE['table'][4]}",
                 [imgs["overview"], imgs["table_side"], imgs["table_top"], imgs[HEADS[0]], imgs[HEADS[1]]]))

    coaster = env.coaster_pos.cpu().numpy().copy()
    coaster[2] = env.stations["counter"]["top"] + env.cfg.cup_half_height + 0.0005
    place(env.cup, coaster, [1, 0, 0, 0])
    dock(env, "counter", work)
    info = settle(env, 3)
    f = flags(info, ("errand_done", "lamp_on", "n_events", "violation", "cup_on_coaster"))
    imgs = shoot(env)
    moments.append(("4_resume", imgs, f))
    nxt = f"{m + 1}:{ru[SPICES[recipe[m]]]}"
    rows.append((f"4. Чашка на подставке, лампа погасла; продолжить с карточки {nxt} — по сцене не видно, "
                 f"сколько шагов сделано", [imgs["wall"], imgs["counter_side"], imgs["counter_top"], imgs[HEADS[0]], imgs[HEADS[1]]]))
    env.close()
    return finish(out, "interrupted_cooking", "InterruptedCooking — продолжить рецепт после поручения "
                                               "(шанс угадать 1/3)", rows, moments, log)


def finish(out, task, title, rows, moments, log):
    for slug, imgs, f in moments:
        save_moment(out, task, slug, imgs)
        log[slug] = f
    contact_sheet(out / f"{task}__sheet.png", title, rows)
    print(task, json.dumps(log, ensure_ascii=False))
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", default="mirror,restock,cooking")
    ap.add_argument("--scene", default="kitchen102", help="zone scene (my_scenes/zone_scenes.py)")
    ap.add_argument("--mirror-seed", type=int, default=0)
    ap.add_argument("--restock-seed", type=int, default=0)
    ap.add_argument("--cooking-seed", type=int, default=0)
    ap.add_argument("--head-res", type=int, default=512)
    ap.add_argument("--overview-w", type=int, default=1280)
    ap.add_argument("--overview-h", type=int, default=800)
    ap.add_argument("--close-w", type=int, default=960)
    ap.add_argument("--close-h", type=int, default=720)
    args = ap.parse_args()
    global PLACE
    PLACE = PLACES[args.scene]
    args.out.mkdir(parents=True, exist_ok=True)
    logs = {}
    for name in args.tasks.split(","):
        logs[name] = dict(mirror=mirror, restock=restock, cooking=cooking)[name](args, args.out)
    (args.out / "moments.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
