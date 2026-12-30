import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .perception import SCENE_LABELS
from .simulation import RobotCamera, make_refined_env


def main():
    parser = argparse.ArgumentParser(description="Render grouped camera training examples from Midori")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=180)
    parser.add_argument("--seed", type=int, default=71200)
    args = parser.parse_args()
    if args.scenes < 12 or args.output.exists():
        parser.error("Use at least twelve scenes and a new output folder")
    images = args.output / "images"
    images.mkdir(parents=True)
    env = make_refined_env("course", 0.025)
    camera = RobotCamera(env.model)
    try:
        floor_color = env.model.geom_rgba[env.floor_geom_id, :3].copy()
        light_color = env.model.light_diffuse.copy()
        with (args.output / "vision.jsonl").open("w", encoding="utf-8") as manifest:
            for scene in range(args.seed, args.seed + args.scenes):
                env.reset(seed=scene)
                rng = np.random.default_rng(scene)
                model, data = env.model, env.data
                model.geom_rgba[env.floor_geom_id, :3] = floor_color * rng.uniform(0.64, 1.0, 3)
                model.light_diffuse[:] = light_color * rng.uniform(0.70, 1.0)
                geom, mocap = env.course_geoms[0], env.course_mocaps[0]
                model.geom_rgba[geom, :3] = rng.uniform([0.22, 0.20, 0.16], [0.88, 0.67, 0.63])
                data.mocap_pos[env.course_mocaps[1:]] = [0, 0, 5]
                qadr = env.root_qpos_address
                yaw = float(rng.uniform(-0.14, 0.14))
                data.qpos[qadr + 3:qadr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
                data.qpos[qadr + 2] += rng.uniform(-0.014, 0.014)
                distance = float(rng.uniform(0.22, 0.9))
                lateral = float(rng.uniform(-0.12, 0.12))
                width = float(rng.uniform(0.035, 0.09))
                heights = (0, rng.uniform(0.015, 0.025), rng.uniform(0.065, 0.13))
                for label, height in zip(SCENE_LABELS, heights):
                    x = float(data.qpos[qadr] + distance)
                    if height:
                        model.geom_size[geom] = [width / 2, 1.25, height / 2]
                        data.mocap_pos[mocap] = [x, lateral, height / 2]
                    else:
                        data.mocap_pos[mocap] = [0, 0, 5]
                    mujoco.mj_forward(model, data)
                    path = images / f"{scene}_{label}.png"
                    Image.fromarray(camera.capture(data)).save(path)
                    manifest.write(json.dumps({"path": path.relative_to(args.output).as_posix(),
                                               "label": label, "group": f"sim-{scene}"}) + "\n")
        print(f"Wrote {args.scenes * 3} images and vision.jsonl in {args.output}")
    finally:
        camera.close()
        env.close()


if __name__ == "__main__":
    main()
