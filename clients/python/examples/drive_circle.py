"""Real-time mode: drive a wheeled robot in a circle and look through its camera.

Play ELab_Hills or ELab_Props in Unreal first, then:  python drive_circle.py [robot]
"""

import sys
import time

import elab

robot = sys.argv[1] if len(sys.argv) > 1 else "Rover"

with elab.connect() as sim:
    info = sim.info()
    print(f"{info['level']}: timestep {info['timestep']} s, mode {info['mode']}")
    for r in info["robots"]:
        drive = r["drive"]["type"] if r["drive"] else "-"
        print(f"  {r['name']:<12} joints {len(r['joints']):>2}  actuators {len(r['actuators']):>2}  "
              f"cameras {[c['name'] for c in r['cameras']]}  drive {drive}")

    sim.drive(robot, speed=1.0, turn=30.0)  # 1 m/s, turning right at 30 deg/s
    for _ in range(6):
        time.sleep(1.0)
        s = sim.state([robot])
        r = s["robots"][robot]
        x, y, z = r["root"]["pos"]
        print(f"t={s['time']:6.2f} s  pos ({x:6.2f}, {y:6.2f}, {z:5.2f}) m  "
              f"speed {r['forward_speed']:5.2f} m/s  turn {r['yaw_rate_deg']:6.1f} deg/s")
    sim.drive(robot, speed=0.0, turn=0.0)

    cams = [c["name"] for r in info["robots"] if r["name"] == robot for c in r["cameras"]]
    if cams:
        img = sim.images(cams[:1])[cams[0]]
        depth = img["depth"]
        valid = depth[depth > 0] if depth is not None else []
        print(f"{cams[0]}: rgb {img['rgb'].shape} at step {img['step']}, "
              f"depth median {float(sorted(valid)[len(valid) // 2]) if len(valid) else float('nan'):.2f} m")
